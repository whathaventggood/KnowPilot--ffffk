import json
from datetime import UTC, datetime

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI
from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.db import Base
from app.errors import AppError
from app.main import create_app
from app.models import AgentRun, Conversation, Message, Task
from app.providers import ChatReply, OpenAIChat, ToolCall
from app.services.conversations import recent_messages


class HistoryChat:
    """Deterministic provider that can only answer from the messages it receives."""

    def __init__(self):
        self.requests = []

    def complete(self, messages, _tools):
        self.requests.append([dict(message) for message in messages])
        history = messages[:-1]
        remembered = next(
            (
                message["content"]
                for message in reversed(history)
                if message["role"] == "assistant" and "8241" in message["content"]
            ),
            None,
        )
        last_user = messages[-1]["content"]
        if any(marker in last_user for marker in ("多少", "复述", "是什么")):
            if remembered:
                return ChatReply("你让我记住的随机数是 8241。")
            return ChatReply("本轮之前的对话里没有这个随机数。")
        return ChatReply("好的，我记住了：8241。")


def create_sqlite_engine():
    engine = create_engine(
        "sqlite+pysqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    return engine


def send(client, conversation, message, intent="answer", allow_write=False):
    response = client.post(
        f"/conversations/{conversation}/runs",
        json={
            "message": message,
            "intent": intent,
            "allow_write": allow_write,
            "request_id": __import__("uuid").uuid4().hex,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_history_is_loaded_after_refresh_and_isolated_between_conversations():
    engine = create_sqlite_engine()
    chat = HistoryChat()
    try:
        with TestClient(create_app(Settings(_env_file=None), engine=engine, chat=chat)) as client:
            conversation = client.post("/conversations", json={}).json()["id"]
            first = send(client, conversation, "请记住这个随机数：8241")
            second = send(client, conversation, "我刚才让你记住的随机数是多少？")
            assert first["answer"].startswith("好的")
            assert "8241" in second["answer"]
            second_request = chat.requests[-1]
            assert any(
                message["role"] == "user" and "8241" in message["content"]
                for message in second_request
            )
            assert any(
                message["role"] == "assistant" and "8241" in message["content"]
                for message in second_request
            )

        # 关闭并重新打开应用，等价于刷新页面并重启后端。历史仍在数据库中。
        with TestClient(create_app(Settings(_env_file=None), engine=engine, chat=chat)) as client:
            third = send(client, conversation, "再复述一次那个随机数")
            assert "8241" in third["answer"]
            other = client.post("/conversations", json={}).json()["id"]
            isolated = send(client, other, "我刚才让你记住的随机数是多少？")
            assert "没有这个随机数" in isolated["answer"]
            isolated_request = chat.requests[-1]
            assert not any("8241" in message["content"] for message in isolated_request[:-1])
    finally:
        engine.dispose()


class DirectHistoryChat:
    def __init__(self):
        self.requests = []
        self.wrote = False

    def complete(self, messages, tools):
        self.requests.append([dict(message) for message in messages])
        names = [schema["function"]["name"] for schema in tools]
        if names != ["create_task"]:
            return ChatReply("好的，我记住了：2027 年 1 月 1 日买苹果。")
        last = messages[-1]
        if last["role"] == "tool":
            return ChatReply("已按历史创建待办。")
        history = "\n".join(message["content"] for message in messages[:-1])
        assert "买苹果" in history
        self.wrote = True
        return ChatReply(
            tool_calls=[
                ToolCall(
                    "history-create",
                    "create_task",
                    json.dumps(
                        {
                            "title": "买苹果",
                            "description": "根据上一轮对话确认的事项",
                            "due_on": "2027-01-01",
                        },
                        ensure_ascii=False,
                    ),
                )
            ]
        )


def test_direct_task_mode_can_use_history_but_requires_current_write_permission():
    engine = create_sqlite_engine()
    chat = DirectHistoryChat()
    try:
        with TestClient(create_app(Settings(_env_file=None), engine=engine, chat=chat)) as client:
            conversation = client.post("/conversations", json={}).json()["id"]
            first = send(client, conversation, "提醒我 2027 年 1 月 1 日买苹果")
            assert first["status"] == "completed"
            created = send(
                client, conversation, "帮我创建待办", intent="direct_task", allow_write=True
            )
            assert created["status"] == "completed"
            assert chat.wrote
            assert created["created_task_ids"] == [1]
            assert "买苹果" in created["answer"]

            denied = send(client, conversation, "帮我再创建一次待办", intent="direct_task")
            assert denied["created_task_ids"] == []
            with Session(engine) as session:
                assert session.scalar(select(func.count()).select_from(Task)) == 1
    finally:
        engine.dispose()


class TimeoutThenContinueChat:
    def __init__(self):
        self.requests = []

    def complete(self, messages, _tools):
        self.requests.append([dict(message) for message in messages])
        if len(self.requests) == 1:
            raise AppError("model_timeout", "The chat model timed out", 504)
        if messages[-1]["role"] == "tool":
            return ChatReply("已处理上一轮事项。")
        if "本轮为直接建待办" in messages[0]["content"]:
            # 只有实际收到第一轮原文，才可能从中提取两件事。
            previous = [m["content"] for m in messages[1:-1] if m["role"] == "user"]
            if not previous:
                return ChatReply("没有上一轮上下文。")
            assert "挑大粪" in previous[-1] and "买一斤水果" in previous[-1]
            return ChatReply(
                tool_calls=[
                    ToolCall(f"continue-{i}", "create_task", json.dumps({"title": title}))
                    for i, title in enumerate(("挑大粪", "买一斤水果"))
                ]
            )
        previous = [m["content"] for m in messages[1:-1] if m["role"] == "user"]
        return ChatReply(previous[-1] if previous else "没有上一轮上下文。")


@pytest.mark.parametrize("next_intent", ["answer", "direct_task"])
def test_continue_after_timeout_keeps_original_request_and_current_permissions(next_intent):
    engine = create_sqlite_engine()
    chat = TimeoutThenContinueChat()
    original = "这周日我要挑大粪，然后买一斤水果"
    try:
        with TestClient(create_app(Settings(_env_file=None), engine=engine, chat=chat)) as client:
            conversation = client.post("/conversations", json={}).json()["id"]
            first = send(client, conversation, original, intent="knowledge_task", allow_write=True)
            assert first["status"] == "failed"
            assert first["error"]["code"] == "model_timeout"
            assert first["created_task_ids"] == []
            visible = client.get(f"/conversations/{conversation}/messages").json()["items"]
            assert [m["content"] for m in visible] == [original, first["answer"]]

        # 不依赖进程内缓存。首轮失败后重启，再在同一会话发送“继续”。
        with TestClient(create_app(Settings(_env_file=None), engine=engine, chat=chat)) as client:
            second = send(client, conversation, "继续", intent=next_intent, allow_write=True)
            assert second["status"] == "completed"
            sent = chat.requests[1]
            assert sent[1:-1] == [
                {"role": "user", "content": original},
                {"role": "assistant", "content": first["answer"]},
            ]
            assert sent[-1] == {"role": "user", "content": "继续"}
            if next_intent == "direct_task":
                assert len(second["created_task_ids"]) == 2
            else:
                assert second["answer"] == original
                assert second["allow_write"] is False
                assert second["created_task_ids"] == []
            with Session(engine) as session:
                titles = list(session.scalars(select(Task.title).order_by(Task.id)))
                assert titles == (["挑大粪", "买一斤水果"] if next_intent == "direct_task" else [])
    finally:
        engine.dispose()


@pytest.mark.parametrize("status", ["completed", "failed", "max_steps", "interrupted"])
def test_history_window_includes_all_terminal_turns_and_excludes_running(status):
    engine = create_sqlite_engine()
    try:
        with Session(engine) as session:
            conversation = Conversation(title="历史窗口")
            other = Conversation(title="其他会话")
            session.add_all([conversation, other])
            session.flush()
            for conversation_id, run_status, content in (
                (conversation.id, "completed", "已超出窗口的旧消息"),
                (other.id, "completed", "其他会话的秘密"),
                (conversation.id, status, "上一轮原始任务"),
                (conversation.id, "running", "正在恢复的当前请求"),
            ):
                run = AgentRun(
                    conversation_id=conversation_id,
                    status=run_status,
                    allow_write=False,
                    ended_at=datetime.now(UTC) if run_status != "running" else None,
                )
                session.add(run)
                session.flush()
                session.add(Message(run_id=run.id, role="user", content=content))
                # 中断可能发生在最终助手消息写入之前。
                if run_status not in {"interrupted", "running"}:
                    session.add(
                        Message(run_id=run.id, role="assistant", content=f"结果：{content}")
                    )
            session.commit()
            history = recent_messages(session, conversation.id, 1)
            assert history[0] == {"role": "user", "content": "上一轮原始任务"}
            assert history[1]["role"] == "assistant"
            assert len(history) == 2
            if status == "interrupted":
                assert "中断" in history[1]["content"]
            else:
                assert history[1]["content"] == "结果：上一轮原始任务"
            assert recent_messages(session, conversation.id, 0) == []
    finally:
        engine.dispose()


def test_interrupted_history_keeps_committed_task_receipt_without_final_reply():
    engine = create_sqlite_engine()
    chat = HistoryChat()
    try:
        with TestClient(create_app(Settings(_env_file=None), engine=engine, chat=chat)) as client:
            conversation = client.post("/conversations", json={}).json()["id"]
            first = send(client, conversation, "买苹果", intent="direct_task", allow_write=True)
            assert len(first["created_task_ids"]) == 1
            task_id = first["created_task_ids"][0]
            # 模拟工具已提交，但进程没有机会保存最终回复。
            with Session(engine) as session:
                session.execute(
                    delete(Message).where(
                        Message.run_id == first["id"], Message.role == "assistant"
                    )
                )
                run = session.get(AgentRun, first["id"])
                run.status = "interrupted"
                run.task_outcome = None
                session.commit()

            second = send(client, conversation, "继续")
            assert second["status"] == "completed"
            history = chat.requests[-1][1:-1]
            assert history[0] == {"role": "user", "content": "买苹果"}
            assert history[1]["role"] == "assistant"
            assert "中断" in history[1]["content"]
            assert f"#{task_id}「买苹果」" in history[1]["content"]
            assert "勿重复创建" in history[1]["content"]
            with Session(engine) as session:
                assert session.scalar(select(func.count()).select_from(Task)) == 1
    finally:
        engine.dispose()


def test_openai_stream_request_contains_failed_turn_history(monkeypatch):
    """检查真正序列化给 OpenAI 兼容接口的 messages，外部网络由 MockTransport 替代。"""
    requests = []

    def upstream(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            raise httpx.ReadTimeout("injected timeout", request=request)
        chunk = {"choices": [{"index": 0, "delta": {"content": "你说过周日要做两件事。"}}]}
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {json.dumps(chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode(),
        )

    def stub_client(*_args):
        return OpenAI(
            api_key="test-key",
            http_client=httpx.Client(transport=httpx.MockTransport(upstream)),
            max_retries=0,
        )

    monkeypatch.setattr("app.providers._client", stub_client)
    chat = OpenAIChat(Settings(_env_file=None, chat_api_key="test-key", chat_model="test-model"))
    engine = create_sqlite_engine()
    try:
        with TestClient(create_app(Settings(_env_file=None), engine=engine, chat=chat)) as client:
            conversation = client.post("/conversations", json={}).json()["id"]
            original = "这周日我要挑大粪，然后买一斤水果"
            first = send(client, conversation, original)
            assert first["status"] == "failed"
            assert first["error"]["code"] == "model_timeout"
            second = send(client, conversation, "继续")
            assert second["status"] == "completed"
            assert second["answer"] == "你说过周日要做两件事。"
            assert requests[1]["stream"] is True
            assert requests[1]["messages"][1:] == [
                {"role": "user", "content": original},
                {"role": "assistant", "content": first["answer"]},
                {"role": "user", "content": "继续"},
            ]
    finally:
        chat.close()
        engine.dispose()
