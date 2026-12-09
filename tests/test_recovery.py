import hashlib
import json
import time
from datetime import UTC, date, datetime, timedelta
from threading import Barrier, Thread
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.agent.store import RunStore
from app.config import Settings
from app.db import Base
from app.main import create_app
from app.models import AgentRun, AgentStep, Conversation, Message, Task
from app.providers import ChatReply, ToolCall
from app.schemas import RunCreate


class PlainChat:
    def complete(self, _messages, _tools):
        return ChatReply("已处理。")


class FailingChat:
    def complete(self, _messages, _tools):
        raise AssertionError("直接建待办不应调用模型")


def sqlite_engine():
    engine = create_engine(
        "sqlite+pysqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    return engine


def add_stale_run(
    engine, *, message="你好", intent="answer", request_id=None, request_fingerprint=None
):
    with Session(engine) as session:
        conversation = Conversation(title="恢复测试")
        session.add(conversation)
        session.flush()
        past = datetime.now(UTC) - timedelta(minutes=5)
        run = AgentRun(
            conversation_id=conversation.id,
            status="running",
            allow_write=intent != "answer",
            intent=intent,
            request_id=request_id,
            request_fingerprint=request_fingerprint,
            lease_owner="dead-process",
            lease_expires_at=past,
            heartbeat_at=past,
        )
        session.add(run)
        session.flush()
        session.add(Message(run_id=run.id, role="user", content=message))
        session.commit()
        return conversation.id, run.id


def read_sse(client, path):
    payloads = []
    event_name = None
    with client.stream("GET", path) as response:
        for line in response.iter_lines():
            if line.startswith("event: "):
                event_name = line[7:]
            elif line.startswith("data: "):
                payloads.append((event_name, json.loads(line[6:])))
    return payloads


def test_startup_recovery_marks_interrupted_and_unblocks_conversation():
    engine = sqlite_engine()
    conversation_id, run_id = add_stale_run(engine)
    try:
        with TestClient(
            create_app(Settings(_env_file=None), engine=engine, chat=PlainChat())
        ) as client:
            assert client.app.state.recovered_runs == 1
            recovered = client.get(f"/agent-runs/{run_id}").json()
            assert recovered["status"] == "interrupted"
            assert recovered["error"]["code"] == "run_interrupted"
            history = client.get(f"/conversations/{conversation_id}/runs").json()
            assert history["items"][0]["id"] == run_id
            assert history["items"][0]["status"] == "interrupted"
            response = client.post(
                f"/conversations/{conversation_id}/runs",
                json={"message": "恢复后继续对话", "intent": "answer"},
            )
            assert response.status_code == 201, response.text
            assert response.json()["status"] == "completed"
            # 遗留 running 已被收尾，会话可以正常删除。
            assert client.delete(f"/conversations/{conversation_id}").status_code == 204
    finally:
        engine.dispose()


def test_interrupted_sse_for_known_request_reports_terminal_state():
    engine = sqlite_engine()
    request_id = str(uuid4())
    conversation_id, run_id = add_stale_run(engine, request_id=request_id)
    try:
        with TestClient(
            create_app(Settings(_env_file=None), engine=engine, chat=PlainChat())
        ) as client:
            events = read_sse(
                client,
                f"/conversations/{conversation_id}/runs/by-request/{request_id}/events",
            )
            names = [name for name, _ in events]
            assert "error" in names and "done" in names
            done = next(data for name, data in events if name == "done")
            assert done["id"] == run_id
            assert done["status"] == "interrupted"
            errors = [data for name, data in events if name == "error"]
            assert errors[0]["code"] == "run_interrupted"
    finally:
        engine.dispose()


def test_same_request_resumes_interrupted_run_without_duplicate_task():
    engine = sqlite_engine()
    message = "2027 年 1 月 1 日买苹果"
    request_id = str(uuid4())
    payload = RunCreate(
        message=message, intent="direct_task", allow_write=True, request_id=request_id
    )
    fingerprint = hashlib.sha256(
        payload.model_dump_json(exclude={"request_id"}).encode()
    ).hexdigest()
    conversation_id, run_id = add_stale_run(
        engine,
        message=message,
        intent="direct_task",
        request_id=request_id,
        request_fingerprint=fingerprint,
    )
    with Session(engine) as session:
        task = Task(title="买苹果", description="", due_on=date(2027, 1, 1))
        session.add(task)
        session.flush()
        result = {
            "ok": True,
            "data": {
                "id": task.id,
                "title": "买苹果",
                "description": "",
                "status": "pending",
                "due_on": "2027-01-01",
            },
        }
        session.add(
            AgentStep(
                run_id=run_id,
                sequence=1,
                kind="tool",
                status="succeeded",
                tool_call_id="direct-create-1",
                call_key=hashlib.sha256(b"old-call").hexdigest(),
                fingerprint=hashlib.sha256(b"old-fingerprint").hexdigest(),
                tool_name="create_task",
                arguments={
                    "title": "买苹果",
                    "description": "",
                    "status": "pending",
                    "due_on": "2027-01-01",
                },
                result=result,
                duration_ms=1,
            )
        )
        session.commit()
        task_id = task.id
    try:
        with TestClient(
            create_app(Settings(_env_file=None), engine=engine, chat=FailingChat())
        ) as client:
            response = client.post(
                f"/conversations/{conversation_id}/runs",
                json={
                    "message": message,
                    "intent": "direct_task",
                    "allow_write": True,
                    "request_id": request_id,
                },
            )
            assert response.status_code == 201, response.text
            resumed = response.json()
            assert resumed["id"] == run_id
            assert resumed["status"] == "completed"
            assert resumed["created_task_ids"] == [task_id]
            assert resumed["task_outcome"]["tasks"][0]["id"] == task_id
            with Session(engine) as session:
                assert session.scalar(select(func.count()).select_from(Task)) == 1
                statuses = list(session.scalars(select(AgentRun.status)))
                assert statuses == ["completed"]
    finally:
        engine.dispose()


def test_heartbeat_keeps_long_run_alive_and_expired_lease_is_recovered():
    engine = sqlite_engine()
    sessions = sessionmaker(engine)
    with Session(engine) as session:
        conversation = Conversation(title="租约")
        session.add(conversation)
        session.commit()
        conversation_id = conversation.id
    store = RunStore(sessions, 6, lease_seconds=0.9)
    try:
        started = store.start(
            conversation_id,
            "长任务",
            True,
            intent="direct_task",
            request_id=None,
            fingerprint=None,
            owner="owner-a",
        )
        with store.keep_lease(started.id, "owner-a"):
            time.sleep(2.2)
            assert store.owns_lease(started.id, "owner-a")
        # 心跳停止后租约过期，读取时由恢复逻辑收尾为 interrupted。
        time.sleep(1.2)
        assert not store.owns_lease(started.id, "owner-a")
        recovered = store.get(started.id)
        assert recovered.status == "interrupted"
        assert recovered.error["code"] == "run_interrupted"

        expired = store.start(
            conversation_id,
            "另一个长任务",
            True,
            intent="direct_task",
            request_id=None,
            fingerprint=None,
            owner="owner-b",
        )
        time.sleep(1.2)
        assert not store.owns_lease(expired.id, "owner-b")
    finally:
        engine.dispose()


def test_expired_lease_blocks_stale_executor_writes():
    engine = sqlite_engine()
    try:
        with TestClient(
            create_app(Settings(_env_file=None), engine=engine, chat=PlainChat())
        ) as client:
            conversation = client.post("/conversations", json={}).json()["id"]
            with client.app.state.runtime_pool.use() as runtime:
                store = runtime.agent.store
                tools = runtime.agent.tools
                started = store.start(
                    conversation,
                    "测试租约写入",
                    True,
                    intent="direct_task",
                    request_id=None,
                    fingerprint=None,
                    owner="owner-a",
                )
                # 模拟另一个执行者接管同一个 Run。
                with Session(engine) as session:
                    run = session.get(AgentRun, started.id)
                    run.lease_owner = "owner-b"
                    session.commit()
                result, recorded = tools.execute(
                    started.id,
                    1,
                    ToolCall("stale", "create_task", json.dumps({"title": "不应写入"})),
                    True,
                    owner="owner-a",
                )
                assert result["ok"] is False
                assert result["error"]["code"] == "lease_lost"
                assert recorded is False
                # 旧执行者也不能覆盖运行状态。
                store.finish(started.id, "completed", "旧的总结", None, owner="owner-a")
                with Session(engine) as session:
                    run = session.get(AgentRun, started.id)
                    assert run.status == "running"
                    assert session.scalar(select(func.count()).select_from(Task)) == 0
    finally:
        engine.dispose()


def test_stale_running_record_does_not_block_conversation_delete():
    engine = sqlite_engine()
    try:
        with TestClient(
            create_app(Settings(_env_file=None), engine=engine, chat=PlainChat())
        ) as client:
            conversation = client.post("/conversations", json={}).json()["id"]
            with Session(engine) as session:
                past = datetime.now(UTC) - timedelta(minutes=1)
                session.add(
                    AgentRun(
                        conversation_id=conversation,
                        status="running",
                        allow_write=False,
                        lease_owner="dead",
                        lease_expires_at=past,
                        heartbeat_at=past,
                    )
                )
                session.commit()
            assert client.delete(f"/conversations/{conversation}").status_code == 204
    finally:
        engine.dispose()


def test_concurrent_takeover_only_one_executor_resumes_interrupted_run():
    try:
        engine = create_engine(Settings().test_database_url)
        with engine.connect():
            pass
    except OperationalError:
        pytest.skip("PostgreSQL test database is unavailable")
    sessions = sessionmaker(engine)
    message = "帮我创建待办：并发恢复"
    request_id = str(uuid4())
    payload = RunCreate(
        message=message, intent="direct_task", allow_write=True, request_id=request_id
    )
    fingerprint = hashlib.sha256(
        payload.model_dump_json(exclude={"request_id"}).encode()
    ).hexdigest()
    with sessions.begin() as session:
        conversation = Conversation(title="并发恢复")
        session.add(conversation)
        session.flush()
        run = AgentRun(
            conversation_id=conversation.id,
            status="interrupted",
            allow_write=True,
            intent="direct_task",
            request_id=request_id,
            request_fingerprint=fingerprint,
            ended_at=datetime.now(UTC),
            error={"code": "run_interrupted", "message": "interrupted"},
        )
        session.add(run)
        session.flush()
        session.add(Message(run_id=run.id, role="user", content=message))
        conversation_id, run_id = conversation.id, run.id
    store = RunStore(sessions, 6, lease_seconds=60)
    barrier = Barrier(2)
    results = []

    def resume(index):
        barrier.wait()
        results.append(
            store.start(
                conversation_id,
                message,
                True,
                intent="direct_task",
                request_id=request_id,
                fingerprint=fingerprint,
                owner=f"owner-{index}",
            )
        )

    threads = [Thread(target=resume, args=(index,)) for index in range(2)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert len(results) == 2
        assert {result.id for result in results} == {run_id}
        winners = [result for result in results if result.replay is None]
        assert len(winners) == 1
        loser = next(result for result in results if result.replay is not None)
        assert loser.replay.status == "running"
    finally:
        with sessions.begin() as session:
            conversation = session.get(Conversation, conversation_id)
            if conversation is not None:
                session.delete(conversation)
        engine.dispose()
