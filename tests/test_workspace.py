import stat

from fastapi.testclient import TestClient

from app.agent.graph import Agent
from app.agent.store import StartedRun
from app.config import Settings
from app.main import create_app
from app.mock_chat import MockChat
from app.providers import ChatReply, ToolCall
from app.schemas import RunCreate
from app.services.web_search import BAIDU_SEARCH_URL, BaiduSearch


def test_model_settings_are_local_private_and_persistent(tmp_path, monkeypatch):
    path = tmp_path / "models.json"
    url = "https://api.siliconflow.cn/v1"
    secret = "test-setting-key"
    web_key = "test-web-search-key"
    payload = {
        "chat": {"provider": "openai", "base_url": url, "model": "model-id", "api_key": secret},
        "embedding": {"provider": "openai", "base_url": url, "model": "BAAI/bge-large-zh-v1.5"},
        "reuse_chat_key": True,
        "web_search": {"provider": "tavily", "api_key": web_key, "limit": 3, "timeout_seconds": 8},
    }

    def client():
        return TestClient(
            create_app(Settings(_env_file=None), model_settings_path=path),
            base_url="http://127.0.0.1:8000",
            client=("127.0.0.1", 40000),
        )

    with client() as browser:
        denied = browser.put(
            "/model-settings", json=payload, headers={"Origin": "https://example.com"}
        )
        assert denied.status_code == 403
        assert not path.exists()
        invalid = browser.put("/model-settings", json={**payload, "invalid": secret})
        assert invalid.status_code == 422
        assert secret not in invalid.text
        before = browser.get("/model-settings")
        assert before.json()["chat"]["provider"] == "mock"
        saved = browser.put("/model-settings", json=payload)
        assert saved.status_code == 200, saved.text
        assert secret not in saved.text
        assert web_key not in saved.text
        assert saved.headers["Cache-Control"] == "no-store"
        assert saved.json()["embedding"]["has_api_key"]
        assert saved.json()["web_search"]["has_api_key"]
        assert saved.json()["web_search"]["limit"] == 3
        with browser.app.state.runtime_pool.use() as runtime:
            assert runtime.agent.chat.model == "model-id"
            assert runtime.knowledge.embeddings.model == "BAAI/bge-large-zh-v1.5"
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

        payload["chat"].update({"base_url": "https://example.com/v1", "api_key": None})
        changed = browser.put("/model-settings", json=payload)
        assert changed.status_code == 422
        assert browser.get("/model-settings").json() == saved.json()
        payload["chat"]["base_url"] = url

        payload["web_search"].update(provider="baidu", api_key=None)
        missing = browser.put("/model-settings", json=payload)
        assert missing.status_code == 422
        assert browser.get("/model-settings").json() == saved.json()

        monkeypatch.setattr(BaiduSearch, "search", lambda self, query: [])
        payload["web_search"]["api_key"] = "new-baidu-key"
        connection = browser.post("/model-settings/test?channel=web_search", json=payload)
        assert connection.json() == {"web_search": "连接通过"}
        saved = browser.put("/model-settings", json=payload)
        assert saved.status_code == 200, saved.text
        assert saved.json()["web_search"]["base_url"] == BAIDU_SEARCH_URL
        assert "new-baidu-key" not in saved.text

    with client() as browser:
        loaded = browser.get("/model-settings")
        assert loaded.json() == saved.json()
        assert secret not in loaded.text
        assert web_key not in loaded.text


class GraphStore:
    def __init__(self):
        self.steps = []

    def start(self, _conversation, _message, allow_write, **_request):
        self.allow_write = allow_write
        return StartedRun(1, [])

    def record_step(self, **step):
        self.steps.append(step)

    def finish(self, _run, status, answer, error, **_lease):
        return status, answer, error


class RecordingTools:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []
        self.redactor = self

    @staticmethod
    def text(value):
        return value

    @staticmethod
    def schemas():
        return [{"function": {"name": name}} for name in ("search_knowledge", "create_task")]

    def execute(self, _run, _sequence, call, allow_write, *, needs_evidence, **_context):
        self.calls.append((call.name, allow_write, needs_evidence))
        if call.name == "search_knowledge":
            return {"ok": True, "data": self.hits}, True
        if not allow_write or needs_evidence:
            return {"ok": False, "error": {"message": "没有写入权限或依据"}}, True
        return {"ok": True, "data": {"id": 2, "title": "报销", "description": "[D1#R1#C0]"}}, True


def test_read_only_and_grounded_write_go_through_agent_graph():
    evidence = [{"excerpt": "公司报销要求提交发票", "citation": "[D1#R1#C0]"}]
    question = "报销制度里要求提交哪些材料？创建待办怎么操作？"
    tools = RecordingTools(evidence)
    agent = Agent(MockChat(), tools, GraphStore(), Settings(_env_file=None))
    status, answer, _ = agent.run(1, RunCreate(message=question, intent="answer", allow_write=True))
    assert status == "completed"
    assert "[D1#R1#C0]" in answer
    assert tools.calls == [("search_knowledge", False, False)]

    tools.calls.clear()
    status, answer, _ = agent.run(
        1,
        RunCreate(
            message="报销制度里要求提交哪些材料？并创建待办：提交报销材料",
            intent="knowledge_task",
            allow_write=True,
        ),
    )
    assert status == "completed"
    assert "#2" in answer
    assert tools.calls == [
        ("search_knowledge", True, True),
        ("create_task", True, False),
    ]

    tools.hits = []
    tools.calls.clear()
    _, answer, _ = agent.run(
        1, RunCreate(message=question, intent="knowledge_task", allow_write=True)
    )
    assert "知识库里没有检索到" in answer
    assert tools.calls == [("search_knowledge", True, True)]


def test_model_cannot_search_and_write_in_same_round():
    class PrematureWriter:
        def complete(self, messages, tools):
            if any(message["role"] == "tool" for message in messages):
                return ChatReply("操作结束。")
            assert [schema["function"]["name"] for schema in tools] == ["search_knowledge"]
            return ChatReply(
                tool_calls=[
                    ToolCall("s", "search_knowledge", "{}"),
                    ToolCall("c", "create_task", "{}"),
                ]
            )

    tools = RecordingTools([{"excerpt": "材料", "citation": "[D1#R1#C0]"}])
    agent = Agent(PrematureWriter(), tools, GraphStore(), Settings(_env_file=None))
    _, answer, _ = agent.run(
        1,
        RunCreate(
            message="按制度创建待办",
            intent="knowledge_task",
            allow_write=True,
        ),
    )
    assert tools.calls[-1] == ("create_task", True, True)
    assert answer == "操作结束。"


def test_model_connection_preserves_provider_diagnosis(monkeypatch):
    import httpx
    from openai import OpenAI

    from app import providers

    chat_id = "deepseek-ai/DeepSeek-V4.1-Flash"
    embedding_id = "BAAI/bge-large-zh-v1.5"
    sensitive = "private upstream diagnostic"
    requested_models = []
    chat_unavailable = False

    def upstream(request):
        import json

        model = json.loads(request.content)["model"]
        requested_models.append((request.url.path, model))
        if request.url.path.endswith("/chat/completions"):
            if chat_unavailable:
                return httpx.Response(503, json={"error": {"message": sensitive}})
            return httpx.Response(
                200,
                json={
                    "id": "test",
                    "object": "chat.completion",
                    "created": 1,
                    "model": chat_id,
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "check",
                                        "type": "function",
                                        "function": {"name": "connection_check", "arguments": "{}"},
                                    }
                                ],
                            },
                        }
                    ],
                },
            )
        if model != embedding_id:
            return httpx.Response(400, json={"error": {"message": sensitive}})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.3, 0.4]}]})

    def stub_client(base_url, key, model, timeout, purpose):
        return OpenAI(
            base_url=base_url,
            api_key=key.get_secret_value(),
            http_client=httpx.Client(transport=httpx.MockTransport(upstream)),
            max_retries=0,
        )

    monkeypatch.setattr(providers, "_client", stub_client)
    url = "https://api.siliconflow.cn/v1"
    payload = {
        "chat": {"provider": "openai", "base_url": url, "model": chat_id, "api_key": "test"},
        "embedding": {"provider": "openai", "base_url": url, "model": chat_id},
        "reuse_chat_key": True,
    }
    with TestClient(
        create_app(Settings(_env_file=None)),
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 40000),
    ) as browser:
        failed = browser.post("/model-settings/test", json=payload)
        assert failed.status_code == 502
        assert "上游 HTTP 400" in failed.json()["detail"]["message"]
        assert "支持 Embeddings" in failed.json()["detail"]["message"]
        assert sensitive not in failed.text
        payload["embedding"]["model"] = embedding_id
        succeeded = browser.post("/model-settings/test", json=payload)
        assert succeeded.json() == {"chat": "工具调用通过", "embedding": "连接通过（2 维）"}

        chat_unavailable = True
        payload["embedding"]["api_key"] = None
        payload["reuse_chat_key"] = False
        chat = browser.post("/model-settings/test?channel=chat", json=payload)
        assert chat.status_code == 502
        assert "上游 HTTP 503" in chat.json()["detail"]["message"]
        assert "模型过载" in chat.json()["detail"]["message"]
        assert sensitive not in chat.text

        payload["reuse_chat_key"] = True
        payload["chat"]["model"] = ""
        embedding = browser.post("/model-settings/test?channel=embedding", json=payload)
        assert embedding.json() == {"embedding": "连接通过（2 维）"}

    assert requested_models == [
        ("/v1/chat/completions", chat_id),
        ("/v1/embeddings", chat_id),
        ("/v1/chat/completions", chat_id),
        ("/v1/embeddings", embedding_id),
        ("/v1/chat/completions", chat_id),
        ("/v1/embeddings", embedding_id),
    ]
