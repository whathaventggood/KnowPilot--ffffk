import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient
from openai import OpenAI
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app import providers
from app.agent.events import RunEventBroker
from app.config import Settings
from app.db import Base
from app.main import create_app
from app.models import Message
from app.providers import ChatDelta, OpenAIChat, ToolCallDelta


def sqlite_engine():
    engine = create_engine(
        "sqlite+pysqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    return engine


class GatedStreamingChat:
    def __init__(self):
        self.first_sent = Event()
        self.release = Event()

    def stream(self, _messages, _tools):
        for text in ("第一段", "第二段", "第三段"):
            yield ChatDelta(content=text)
            if text == "第一段":
                self.first_sent.set()
                assert self.release.wait(8)


class PlainChat:
    def complete(self, _messages, _tools):
        from app.providers import ChatReply

        return ChatReply("简短回答。")


def test_openai_stream_aggregates_text_tool_fragments_and_usage(monkeypatch):
    chunks = [
        {"choices": [{"index": 0, "delta": {"content": "你"}}]},
        {"choices": [{"index": 0, "delta": {"content": "好"}}]},
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "create_task", "arguments": '{"title":'},
                            }
                        ]
                    },
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": '"买苹果"}'},
                            }
                        ]
                    },
                }
            ]
        },
        {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19}},
    ]
    body = (
        b"".join(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode() for chunk in chunks)
        + b"data: [DONE]\n\n"
    )

    def upstream(request):
        payload = json.loads(request.content)
        assert payload["stream"] is True
        assert payload["stream_options"] == {"include_usage": True}
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    def stub_client(base_url, key, model, timeout, purpose):
        del base_url, model, timeout, purpose
        return OpenAI(
            api_key=key.get_secret_value(),
            http_client=httpx.Client(transport=httpx.MockTransport(upstream)),
            max_retries=0,
        )

    monkeypatch.setattr(providers, "_client", stub_client)
    chat = OpenAIChat(
        Settings(
            _env_file=None,
            chat_provider="openai",
            chat_api_key="test-key",
            chat_model="test-model",
        )
    )
    try:
        deltas = list(chat.stream([{"role": "user", "content": "hi"}], []))
    finally:
        chat.close()

    text = "".join(delta.content for delta in deltas if delta.content)
    calls = [delta.tool_call for delta in deltas if delta.tool_call]
    usage = next(delta.usage for delta in deltas if delta.usage)
    assert text == "你好"
    assert calls[0] == ToolCallDelta(0, "call_1", "create_task", '{"title":')
    assert calls[1] == ToolCallDelta(0, None, None, '"买苹果"}')
    assert usage == {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19}


def test_run_event_broker_isolates_runs_and_replays_closed_channel():
    broker = RunEventBroker()

    async def scenario():
        loop = asyncio.get_running_loop()
        first = broker.subscribe(1, loop)
        second = broker.subscribe(2, loop)
        broker.publish(1, "text_delta", {"text": "run-1"})
        broker.publish(2, "text_delta", {"text": "run-2"})
        assert (await first.get(1)).data == {"text": "run-1"}
        assert (await second.get(1)).data == {"text": "run-2"}
        broker.publish(1, "done", {"id": 1})
        assert (await first.get(1)).type == "done"
        assert await first.get(1) is None
        # 回放窗口内的新订阅者仍能看到完整事件序列。
        replay = broker.subscribe(1, loop)
        types = []
        while (event := await replay.get(1)) is not None:
            types.append(event.type)
        assert types == ["text_delta", "done"]
        first.close()
        second.close()
        replay.close()

    asyncio.run(scenario())


def test_sse_sends_real_text_deltas_before_model_finishes():
    engine = sqlite_engine()
    chat = GatedStreamingChat()
    try:
        with TestClient(create_app(Settings(_env_file=None), engine=engine, chat=chat)) as client:
            conversation = client.post("/conversations", json={}).json()["id"]
            path = f"/conversations/{conversation}/runs"
            request_id = str(uuid4())
            with ThreadPoolExecutor(max_workers=2) as executor:
                request = executor.submit(
                    client.post,
                    path,
                    json={
                        "message": "写一段长文",
                        "intent": "answer",
                        "request_id": request_id,
                    },
                )
                assert chat.first_sent.wait(8)
                assert not request.done(), "模型尚未完成时不应已经拿到完整响应"
                deltas = []
                done = None
                event_name = None
                released = False
                with client.stream("GET", f"{path}/by-request/{request_id}/events") as response:
                    for line in response.iter_lines():
                        if line.startswith("event: "):
                            event_name = line[7:]
                        elif line.startswith("data: "):
                            data = json.loads(line[6:])
                            if event_name == "text_delta":
                                deltas.append(data["text"])
                                if not released:
                                    chat.release.set()
                                    released = True
                            elif event_name == "done":
                                done = data
                        if done is not None:
                            break
                assert not request.done() or released
                result = request.result(timeout=8)
                assert result.status_code == 201, result.text
            assert deltas == ["第一段", "第二段", "第三段"]
            assert done["answer"] == "第一段第二段第三段"
            assert result.json()["answer"] == done["answer"]
            with Session(engine) as session:
                rows = list(session.scalars(select(Message)))
            assert [row.role for row in rows] == ["user", "assistant"]
    finally:
        engine.dispose()


class StreamingToolChat:
    def stream(self, messages, _tools):
        if any(message["role"] == "tool" for message in messages):
            yield ChatDelta(content="目前没有待办。")
            return
        yield ChatDelta(content="我先看一下待办。")
        yield ChatDelta(tool_call=ToolCallDelta(0, "call-list", "list_tasks", '{"limit":5}'))


def test_tool_round_discards_provisional_text_and_emits_tool_events():
    engine = sqlite_engine()
    try:
        with TestClient(
            create_app(Settings(_env_file=None), engine=engine, chat=StreamingToolChat())
        ) as client:
            conversation = client.post("/conversations", json={}).json()["id"]
            request_id = str(uuid4())
            response = client.post(
                f"/conversations/{conversation}/runs",
                json={
                    "message": "看看现在有哪些待办",
                    "intent": "answer",
                    "request_id": request_id,
                },
            )
            assert response.status_code == 201, response.text
            events = []
            event_name = None
            with client.stream(
                "GET", f"/conversations/{conversation}/runs/by-request/{request_id}/events"
            ) as stream:
                for line in stream.iter_lines():
                    if line.startswith("event: "):
                        event_name = line[7:]
                    elif line.startswith("data: ") and event_name:
                        events.append((event_name, json.loads(line[6:])))
                        if event_name == "done":
                            break
            names = [name for name, _ in events]
            assert names.index("text_reset") < names.index("tool_started")
            assert names.index("tool_started") < names.index("tool_finished")
            assert names.index("tool_finished") < names.index("done")
            reset = next(data for name, data in events if name == "text_reset")
            assert reset["reason"] == "tool_call"
            done = next(data for name, data in events if name == "done")
            assert done["answer"] == "目前没有待办。"
            # 工具轮的过程文本不会作为最终回答持久化。
            assert response.json()["answer"] == "目前没有待办。"
    finally:
        engine.dispose()
