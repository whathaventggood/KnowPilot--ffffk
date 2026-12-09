import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from threading import Event
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.agent.direct_task import parse_direct_task
from app.agent.store import RunStore
from app.agent.tools import build_registry
from app.config import Settings
from app.db import Base
from app.errors import AppError
from app.main import create_app
from app.models import Task
from app.providers import ChatReply, ToolCall
from app.schemas import KnowledgeHit, WebCitation
from app.services import tasks
from app.services.knowledge import KnowledgeService, SearchResult

SOURCE = "[D1#R1#C0]"
HIT = KnowledgeHit(
    citation=SOURCE,
    document_id=1,
    title="报销规定",
    source_name=None,
    chunk_index=0,
    revision=1,
    excerpt="报销须提交发票。",
    similarity=0.9,
)


def call(name, identifier, **arguments):
    return ChatReply(tool_calls=[ToolCall(identifier, name, json.dumps(arguments))])


class ScriptedChat:
    def __init__(self):
        self.replies = []
        self.requests = []

    def complete(self, messages, tools):
        self.requests.append((messages, tools))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def public_search():
    class Search:
        queries = []
        unavailable = False

        def search(self, query):
            self.queries.append(query)
            if self.unavailable:
                raise AppError("web_search_timeout", "联网搜索服务响应超时。", 504)
            return [
                WebCitation(
                    citation="[W1]",
                    title="报名公告",
                    url="https://events.example.org/signup",
                    domain="events.example.org",
                    excerpt="2027 年 1 月 1 日前提交报名表。",
                    retrieved_at=datetime.now(UTC),
                )
            ]

    return Search()


@pytest.fixture
def workflow(public_search):
    # The write path only needs relational tables. pgvector remains covered by the PostgreSQL suite.
    engine = create_engine(
        "sqlite+pysqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    chat = ScriptedChat()
    try:
        with TestClient(
            create_app(Settings(_env_file=None), engine=engine, chat=chat, web_search=public_search)
        ) as client:
            conversation = client.post("/conversations", json={}).json()["id"]
            yield client, chat, engine, f"/conversations/{conversation}/runs"
    finally:
        engine.dispose()


def run(client, path, **payload):
    request = {"message": "按报销制度创建待办", "intent": "knowledge_task", "allow_write": True}
    response = client.post(path, json={**request, **payload})
    assert response.status_code == 201, response.text
    return response.json()


def test_direct_date_does_not_call_model_or_search_and_replays_same_request(workflow):
    client, chat, engine, path = workflow
    request_id = str(uuid4())
    payload = {
        "message": "2027 年 1 月 1 日买苹果",
        "intent": "direct_task",
        "request_id": request_id,
    }
    created = run(client, path, **payload)
    assert created["task_outcome"]["tasks"] == [
        {"id": 1, "title": "买苹果", "due_on": "2027-01-01"}
    ]
    assert created["id"] == run(client, path, **payload)["id"]
    assert client.get(f"{path}/by-request/{request_id}").json() == created
    conflict = client.post(path, json={**payload, "message": "买梨", "allow_write": True})
    assert conflict.status_code == 409
    new = run(client, path, **{**payload, "request_id": str(uuid4())})
    assert new["created_task_ids"] == [2]
    assert not chat.requests
    with Session(engine) as session:
        assert len(list(session.scalars(select(Task)))) == 2
    assert client.patch("/tasks/1", json={"due_on": None}).json()["due_on"] is None


def test_relative_date_is_parsed_from_local_today():
    assert parse_direct_task("明天提交发票", date(2026, 12, 31)).due_on == date(2027, 1, 1)
    assert parse_direct_task("2027-01-01 买苹果", date(2026, 12, 31)).title == "买苹果"
    assert parse_direct_task("明天和后天都买苹果", date(2026, 12, 31)) is None
    assert parse_direct_task("明天不要买苹果", date(2026, 12, 31)) is None


def test_clear_knowledge_task_creates_two_personal_todos_and_can_be_replayed(
    workflow, public_search
):
    client, chat, _, path = workflow
    request_id = str(uuid4())
    payload = {"message": "周日我要买苹果，并且挑一坨大粪", "request_id": request_id}
    created = run(client, path, **payload)
    tasks_created = created["task_outcome"]["tasks"]
    assert [task["title"] for task in tasks_created] == ["买苹果", "挑一坨大粪"]
    assert tasks_created[0]["due_on"] == tasks_created[1]["due_on"]
    assert date.fromisoformat(tasks_created[0]["due_on"]).weekday() == 6
    assert run(client, path, **payload)["created_task_ids"] == created["created_task_ids"]
    assert not chat.requests and not public_search.queries
    with client.stream("GET", f"{path}/by-request/{request_id}/events") as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        events = list(response.iter_lines())
    assert "event: done" in events
    done = None
    event_name = None
    for line in events:
        if line.startswith("event: "):
            event_name = line[7:]
        elif line.startswith("data: ") and event_name == "done":
            done = json.loads(line[6:])
    assert done is not None
    assert done["id"] == created["id"]


def test_irrelevant_local_hit_can_trigger_public_search_for_grounded_task(
    workflow, public_search, monkeypatch
):
    client, chat, _, path = workflow
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([HIT]))
    chat.replies = [
        call("search_knowledge", "local", query="公开竞赛报名"),
        call(
            "report_missing_evidence",
            "decline",
            reason="报销规定不包含报名要求",
            missing=["报名要求"],
        ),
        call("create_task", "write", title="提交报名表", description="报名要求 [W1]"),
        ChatReply("完成。"),
    ]
    result = run(client, path, message="根据公开竞赛通知创建待办：提交报名表")
    assert result["task_outcome"]["status"] == "created"
    assert result["web_citations"][0]["citation"] == "[W1]"
    assert public_search.queries == ["公开竞赛通知"]


@pytest.mark.parametrize(
    ("error", "failure"),
    [
        (None, "knowledge_no_match"),
        (AppError("embedding_timeout", "timeout", 504), "embedding_timeout"),
    ],
)
def test_empty_search_and_embedding_timeout_are_distinct(workflow, monkeypatch, error, failure):
    client, chat, _, path = workflow

    def search(*_):
        if error:
            raise error
        return SearchResult([])

    monkeypatch.setattr(KnowledgeService, "search_with_details", search)
    chat.replies = [call("search_knowledge", "search", query="发票"), ChatReply("未找到资料。")]
    result = run(client, path)
    assert result["task_outcome"]["failures"][0]["code"] == failure
    assert result["created_task_ids"] == []


def test_insufficient_evidence_keeps_model_explanation(workflow, monkeypatch):
    client, chat, _, path = workflow
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([HIT]))
    reason = "资料只提到发票，没有提交截止日期。"
    chat.replies = [
        call("search_knowledge", "search", query="发票"),
        call("report_missing_evidence", "missing", reason=reason, missing=["截止日期"]),
        ChatReply(reason),
    ]
    result = run(client, path)
    outcome = result["task_outcome"]
    assert outcome["failures"][0]["code"] == "evidence_insufficient"
    assert outcome["failures"][0]["fields"] == ["截止日期"]
    assert reason in result["answer"]
    assert not result["created_task_ids"]


@pytest.mark.parametrize(
    ("write_args", "allow_write", "fail_in_db", "code"),
    [
        ({"description": SOURCE}, True, False, "invalid_arguments"),
        ({"title": "发票", "description": "[D9#R1#C0]"}, True, False, "invalid_evidence"),
        ({"title": "发票", "description": SOURCE}, False, False, "write_not_allowed"),
        ({"title": "发票", "description": SOURCE}, True, True, "database_write_failed"),
    ],
)
def test_write_failures_preserve_stage_and_leave_no_tasks(
    workflow, monkeypatch, write_args, allow_write, fail_in_db, code
):
    client, chat, engine, path = workflow
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([HIT]))
    if fail_in_db:

        def fail(session, data):
            session.add(Task(**data.model_dump()))
            session.flush()
            raise OperationalError("INSERT", {}, RuntimeError("test"))

        monkeypatch.setattr(tasks, "create_task", fail)
    chat.replies = [
        call("search_knowledge", "search", query="发票"),
        call("create_task", "write", **write_args),
        ChatReply("操作结束。"),
    ]
    result = run(client, path, allow_write=allow_write)
    assert result["task_outcome"]["failures"][0]["code"] == code
    with Session(engine) as session:
        assert not list(session.scalars(select(Task)))


def test_write_is_recovered_after_summary_timeout_and_tool_id_change(workflow, monkeypatch):
    client, chat, _, path = workflow
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([HIT]))
    args = {"title": "提交发票", "description": f"报销须提交发票。{SOURCE}"}
    chat.replies = [
        call("search_knowledge", "search", query="发票"),
        call("create_task", "first", **args),
        call("create_task", "different-id", **args),
        AppError("model_timeout", "chat timeout", 504),
    ]
    request_id = str(uuid4())
    result = run(client, path, request_id=request_id)
    assert result["status"] == "failed"
    assert result["task_outcome"]["status"] == "created"
    assert result["task_outcome"]["failures"][0]["code"] == "model_timeout"
    assert result["created_task_ids"] == [1]
    assert result["citations"][0]["citation"] == SOURCE
    assert client.get("/tasks/1").json()["title"] == "提交发票"
    assert client.get("/tasks/2").status_code == 404
    assert run(client, path, request_id=request_id) == result


def test_search_in_same_model_response_does_not_authorize_write(workflow, monkeypatch):
    client, chat, _, path = workflow
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([HIT]))
    chat.replies = [
        ChatReply(
            tool_calls=[
                ToolCall("search", "search_knowledge", '{"query":"发票"}'),
                ToolCall(
                    "write", "create_task", json.dumps({"title": "提交发票", "description": SOURCE})
                ),
            ]
        ),
        ChatReply("已处理。"),
    ]
    result = run(client, path)
    assert result["task_outcome"]["failures"][0]["code"] == "knowledge_required"
    assert not result["created_task_ids"]


def test_partial_outcome_names_uncreated_tasks(workflow, monkeypatch):
    client, chat, _, path = workflow
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([HIT]))
    chat.replies = [
        call("search_knowledge", "search", query="发票"),
        ChatReply(
            tool_calls=[
                ToolCall(
                    "valid", "create_task", json.dumps({"title": "提交发票", "description": SOURCE})
                ),
                ToolCall(
                    "invalid",
                    "create_task",
                    json.dumps({"title": "填单", "description": "[D2#R1#C0]"}),
                ),
            ]
        ),
        ChatReply("操作结束。"),
    ]
    result = run(client, path)
    assert result["task_outcome"]["status"] == "partial"
    assert result["task_outcome"]["failures"][0]["task_title"] == "填单"
    assert len(result["created_task_ids"]) == 1


def test_unauthorized_model_search_cannot_transmit_data(workflow, public_search):
    client, chat, _, path = workflow
    chat.replies = [call("search_web", "unapproved", query="内部信息"), ChatReply("结束")]
    result = run(client, path, intent="answer", allow_write=False, message="你好")
    steps = client.get(f"/agent-runs/{result['id']}/steps").json()
    assert steps[1]["error"]["code"] == "web_not_authorized"
    assert not public_search.queries


def test_legacy_public_query_checks_local_first_and_persists_source(
    workflow, public_search, monkeypatch
):
    client, chat, _, path = workflow
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([]))
    request_id = str(uuid4())
    chat.replies = [
        call("search_knowledge", "local", query="公开竞赛报名"),
        call(
            "create_task",
            "write",
            title="提交报名表",
            description="报名要求 [W1]",
            due_on="2027-01-01",
        ),
        ChatReply("完成。"),
    ]
    payload = {
        "message": "根据公开竞赛通知创建待办：提交报名表",
        "web_query": "公开竞赛 报名时间 官网",
        "request_id": request_id,
    }
    result = run(client, path, **payload)
    assert result["task_outcome"]["status"] == "created"
    assert result["web_citations"][0]["url"] == "https://events.example.org/signup"
    assert result["created_task_ids"] == [1]
    assert not result["citations"]
    assert run(client, path, **payload) == result
    assert public_search.queries == [payload["web_query"]]
    steps = client.get(f"/agent-runs/{result['id']}/steps").json()
    assert [step["tool_name"] for step in steps if step["kind"] == "tool"] == [
        "search_knowledge",
        "search_web",
        "create_task",
    ]
    assert (
        client.get(f"/agent-runs/{result['id']}").json()["web_citations"] == result["web_citations"]
    )


def test_web_failure_and_private_request_are_distinct(workflow, public_search, monkeypatch):
    client, chat, _, path = workflow
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([]))
    public_search.unavailable = True
    blocked = client.post(
        path,
        json={
            "message": "根据公司内部报销制度创建待办",
            "allow_write": True,
            "intent": "knowledge_task",
            "web_query": "报销制度",
        },
    )
    assert blocked.status_code == 422
    assert blocked.json()["detail"]["code"] == "private_web_request"
    assert not public_search.queries
    chat.replies = [call("search_knowledge", "local", query="竞赛报名")]
    failed = run(client, path, message="公开竞赛报名")
    assert failed["task_outcome"]["failures"][0]["code"] == "web_search_timeout"
    assert "内部知识库未找到足够依据" in failed["answer"]
    assert public_search.queries == ["公开竞赛报名"]


def test_ordinary_chat_answer_is_not_force_overridden_by_rag(workflow, public_search, monkeypatch):
    client, chat, _, path = workflow
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([]))
    chat.replies = [ChatReply("普通对话可以直接回答，不需要检索。")]
    result = run(client, path, intent="answer", message="你好，随便聊聊今天的心情")
    # 普通对话不再由后端强制注入检索调用，模型回答也不会被知识库未命中文案覆盖。
    assert result["answer"] == "普通对话可以直接回答，不需要检索。"
    assert not public_search.queries
    assert len(chat.requests) == 1
    steps = client.get(f"/agent-runs/{result['id']}/steps").json()
    assert [step for step in steps if step["kind"] == "tool"] == []


def test_live_public_question_still_reaches_web_search_after_local_miss(
    workflow, public_search, monkeypatch
):
    client, chat, _, path = workflow
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([]))
    chat.replies = [
        call("search_knowledge", "local", query="公开竞赛报名"),
        ChatReply("报名须在 2027 年 1 月 1 日前提交 [W1]。[W99]"),
    ]
    result = run(client, path, intent="answer", message="帮我查询有关公开竞赛的信息")
    assert public_search.queries == ["公开竞赛"]
    assert "以下根据公开网页整理" in result["answer"]
    assert "[W99]" not in result["answer"]
    assert result["web_citations"][0]["url"] == "https://events.example.org/signup"
    steps = client.get(f"/agent-runs/{result['id']}/steps").json()
    assert [step["tool_name"] for step in steps if step["kind"] == "tool"] == [
        "search_knowledge",
        "search_web",
    ]
    latest_receipts = [message for message in chat.requests[-1][0] if message["role"] == "tool"]
    assert len(latest_receipts) == 1
    assert json.loads(latest_receipts[0]["content"])["public_results"][0]["citation"] == "[W1]"


@pytest.mark.parametrize("local_result", ["found", "failed", "private", "credential", "schedule"])
def test_automatic_fallback_only_runs_on_public_local_miss(
    workflow, public_search, monkeypatch, local_result
):
    client, chat, _, path = workflow

    def look_up(*_):
        if local_result == "failed":
            raise AppError("embedding_timeout", "生成查询向量时超时。", 504)
        return SearchResult([HIT] if local_result == "found" else [])

    monkeypatch.setattr(KnowledgeService, "search_with_details", look_up)
    message = {
        "private": "帮我查询内部培训计划",
        "credential": "查询某项公开信息，token=private-value",
        "schedule": "周四上午十点我要去线下面试",
    }.get(local_result, "帮我查询公开竞赛")
    answer = f"本地文档有相关要求 {SOURCE}" if local_result == "found" else "未找到资料。"
    chat.replies = [call("search_knowledge", "local", query="竞赛报名"), ChatReply(answer)]
    result = run(client, path, intent="answer", message=message)
    assert not public_search.queries
    assert not result["web_citations"]
    if local_result == "found":
        assert result["citations"][0]["title"] == HIT.title


def test_unreferenced_web_results_are_candidates_and_not_evidence(workflow, monkeypatch):
    client, chat, _, path = workflow
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([]))
    chat.replies = [
        call("search_knowledge", "local", query="竞赛报名"),
        ChatReply("未引用的说法 [W99]"),
    ]
    result = run(client, path, intent="answer", message="查询公开竞赛报名")
    assert not result["web_citations"]
    assert result["web_candidates"][0]["citation"] == "[W1]"
    assert "没有给出可核对的结论" in result["answer"]
    assert "未引用的说法" not in result["answer"]


def test_public_local_miss_explains_absent_search_key(workflow, monkeypatch):
    client, chat, _, path = workflow
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([]))
    with client.app.state.runtime_pool.use() as runtime:
        runtime.agent.tools.registry["search_web"] = build_registry(runtime.knowledge)["search_web"]
    chat.replies = [call("search_knowledge", "local", query="公开竞赛报名")]
    result = run(client, path, intent="answer", message="查一下公开竞赛报名信息")
    assert "内部知识库未找到足够依据" in result["answer"]
    assert "还未配置搜索凭证" in result["answer"]
    assert not result["web_citations"]
    assert len(chat.requests) == 1


def test_unreferenced_knowledge_hits_are_candidates(workflow, public_search, monkeypatch):
    client, chat, _, path = workflow
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([HIT]))
    chat.replies = [
        call("search_knowledge", "local", query="发票"),
        ChatReply("可以在下个月申请 [D9#R1#C0]。"),
    ]
    result = run(client, path, intent="answer", message="查询报销要求")
    assert not result["citations"]
    assert result["knowledge_candidates"][0]["citation"] == SOURCE
    assert "没有给出可核对的结论" in result["answer"]
    assert not public_search.queries


def test_model_text_cannot_claim_uncommitted_creation(workflow, monkeypatch):
    client, chat, _, path = workflow
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([HIT]))
    chat.replies = [
        call("search_knowledge", "search", query="发票"),
        ChatReply("已创建待办 #123。"),
    ]
    result = run(client, path)
    assert result["task_outcome"]["status"] == "not_created"
    assert "#123" not in result["answer"]


def test_polls_and_replays_existing_in_flight_run(workflow, monkeypatch):
    client, chat, _, path = workflow
    entered, release = Event(), Event()

    def wait_for_reply(_messages, _tools):
        entered.set()
        assert release.wait(5)
        return ChatReply("已回复。")

    monkeypatch.setattr(chat, "complete", wait_for_reply)
    request_id = str(uuid4())
    payload = {"message": "你好", "intent": "answer", "request_id": request_id}
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(client.post, path, json=payload)
        try:
            assert entered.wait(5)
            progress = client.get(f"{path}/by-request/{request_id}").json()
            assert progress["status"] == "running"
            assert client.post(path, json=payload).json()["id"] == progress["id"]
        finally:
            release.set()
        assert first.result(timeout=5).json()["status"] == "completed"


def test_sse_delivers_progress_before_completion(workflow, monkeypatch):
    client, chat, _, path = workflow
    entered, observed, release = Event(), Event(), Event()
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([HIT]))

    def complete(messages, _tools):
        if messages[-1]["role"] == "user":
            return call("search_knowledge", "local", query="发票")
        entered.set()
        assert release.wait(8)
        return ChatReply(f"报销须提交发票 {SOURCE}。")

    read_request = RunStore.get_request

    def observe(store, conversation_id, request_id):
        run = read_request(store, conversation_id, request_id)
        if run.latest_step and run.latest_step.tool_name == "search_knowledge":
            observed.set()
        return run

    monkeypatch.setattr(chat, "complete", complete)
    monkeypatch.setattr(RunStore, "get_request", observe)
    request_id = str(uuid4())
    with ThreadPoolExecutor(max_workers=2) as executor:
        request = executor.submit(
            run,
            client,
            path,
            intent="answer",
            message="查询报销要求",
            request_id=request_id,
        )
        try:
            assert entered.wait(5)
            stream = executor.submit(client.get, f"{path}/by-request/{request_id}/events")
            assert observed.wait(5)
        finally:
            release.set()
        assert request.result(timeout=5)["status"] == "completed"
        events = stream.result(timeout=5).text
    assert events.index("event: progress") < events.index("event: done")
    assert '"tool_name":"search_knowledge"' in events


def test_keyword_fallback_is_visible_on_successful_creation(workflow, monkeypatch):
    client, chat, _, path = workflow

    def timed_out(*_args):
        raise AppError("embedding_timeout", "timeout", 504)

    monkeypatch.setattr(KnowledgeService, "_embed", timed_out)
    monkeypatch.setattr(KnowledgeService, "_fuse", staticmethod(lambda *_: [HIT]))
    chat.replies = [
        call("search_knowledge", "search", query="发票"),
        call("create_task", "write", title="提交发票", description=SOURCE),
        ChatReply("已处理。"),
    ]
    result = run(client, path)
    assert result["task_outcome"]["status"] == "created"
    assert "关键词检索" in result["task_outcome"]["notices"][0]
    trace = client.get(f"/agent-runs/{result['id']}/steps").json()
    assert trace[1]["result"]["retrieval_fallback"]["code"] == "embedding_timeout"


def test_unused_local_hit_on_public_question_triggers_web_fallback(
    workflow, public_search, monkeypatch
):
    client, chat, _, path = workflow
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([HIT]))
    chat.replies = [
        call("search_knowledge", "local", query="公开竞赛报名"),
        ChatReply("本地片段与问题无关，无法回答。"),
        ChatReply("报名截止日期为 2027-01-01 [W1]。"),
    ]
    result = run(client, path, intent="answer", message="帮我查询公开竞赛的信息")
    assert public_search.queries == ["公开竞赛"]
    assert "以下根据公开网页整理" in result["answer"]
    assert result["web_citations"][0]["citation"] == "[W1]"
    steps = client.get(f"/agent-runs/{result['id']}/steps").json()
    assert [step["tool_name"] for step in steps if step["kind"] == "tool"] == [
        "search_knowledge",
        "search_web",
    ]
    assert len(chat.requests) == 3


def test_weak_local_hit_cannot_block_public_web_fallback(workflow, public_search, monkeypatch):
    client, chat, _, path = workflow
    weak = HIT.model_copy(update={"similarity": 0.28})
    monkeypatch.setattr(KnowledgeService, "search_with_details", lambda *_: SearchResult([weak]))
    chat.replies = [
        call("search_knowledge", "local", query="展览信息"),
        ChatReply("只有一条无关片段 [D1#R1#C0]，无法确认展期。"),
        ChatReply("公开公告显示展期为 2027-01-01 [W1]。"),
    ]
    result = run(client, path, intent="answer", message="帮我查询公开展览的信息")
    assert public_search.queries == ["公开展览"]
    assert result["web_citations"][0]["citation"] == "[W1]"
    assert "以下根据公开网页整理" in result["answer"]
