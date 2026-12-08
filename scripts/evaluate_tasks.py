"""Measure task routing and write outcomes using deterministic providers and an empty database."""

import argparse
import json
from dataclasses import dataclass
from math import ceil
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.db import Base
from app.errors import AppError
from app.main import create_app
from app.schemas import KnowledgeHit, RunIntent
from app.services.knowledge import KnowledgeService, SearchResult


@dataclass(frozen=True)
class Case:
    name: str
    message: str
    intent: RunIntent
    expected_outcome: str | None
    expected_failure: str | None = None
    expected_due_on: str | None = None
    expected_models: int | None = None
    write: bool = True
    replay: bool = False


CASES = (
    Case(
        "direct_date",
        "2027 年 1 月 1 日买苹果",
        "direct_task",
        "created",
        expected_due_on="2027-01-01",
        expected_models=0,
    ),
    Case("direct_undated", "创建待办：核对发票", "direct_task", "created", expected_models=0),
    Case(
        "direct_invalid_date",
        "2027 年 2 月 30 日买苹果",
        "direct_task",
        "not_created",
        "invalid_task_date",
        expected_models=0,
    ),
    Case(
        "direct_unclear", "下周或者再晚些交材料", "direct_task", "not_created", "task_not_requested"
    ),
    Case(
        "direct_forbidden",
        "购买苹果",
        "direct_task",
        "not_created",
        "write_not_allowed",
        expected_models=0,
        write=False,
    ),
    Case("read_only", "你好", "answer", None, expected_models=1),
    Case("document_write", "查报销制度并创建待办：提交报销材料", "knowledge_task", "created"),
    Case(
        "document_empty",
        "依据资料创建待办：购买梨",
        "knowledge_task",
        "not_created",
        "knowledge_no_match",
    ),
    Case(
        "document_insufficient",
        "依据苹果资料创建待办：购买苹果",
        "knowledge_task",
        "not_created",
        "evidence_insufficient",
    ),
    Case(
        "embedding_failure",
        "向量超时场景查制度",
        "knowledge_task",
        "not_created",
        "embedding_timeout",
    ),
    Case("request_replay", "提交报告", "direct_task", "created", expected_models=0, replay=True),
)


def fixture_search(_knowledge, _session, query: str, _count: int) -> SearchResult:
    if "向量超时" in query:
        raise AppError("embedding_timeout", "Embedding timed out", 504)
    if "报销" in query:
        title, excerpt = "报销制度", "报销材料包括付款凭证和发票。"
    elif "苹果" in query:
        title, excerpt = "苹果简介", "苹果是一种水果。"
    else:
        return SearchResult([])
    return SearchResult(
        [
            KnowledgeHit(
                citation="[D1#R1#C0]",
                document_id=1,
                title=title,
                source_name=None,
                chunk_index=0,
                revision=1,
                excerpt=excerpt,
                similarity=0.9,
            )
        ]
    )


def measure(client: TestClient, case: Case) -> dict:
    conversation = client.post("/conversations", json={})
    conversation.raise_for_status()
    path = f"/conversations/{conversation.json()['id']}/runs"
    payload = {
        "message": case.message,
        "intent": case.intent,
        "allow_write": case.write,
        "request_id": str(uuid4()),
    }
    started = perf_counter()
    response = client.post(path, json=payload)
    latency_ms = (perf_counter() - started) * 1000
    response.raise_for_status()
    run = response.json()
    tools = client.get(f"/agent-runs/{run['id']}/steps")
    tools.raise_for_status()
    model_calls = sum(step["kind"] == "model" for step in tools.json())
    outcome = run["task_outcome"] or {}
    failures = outcome.get("failures", [])
    failure = failures[0]["code"] if failures else None
    records = outcome.get("tasks", [])
    expected_count = int(case.expected_outcome == "created")
    replay_ok = not case.replay or client.post(path, json=payload).json() == run
    correct = (
        outcome.get("status") == case.expected_outcome
        and failure == case.expected_failure
        and len(run["created_task_ids"]) == expected_count
        and (not case.expected_due_on or records[0]["due_on"] == case.expected_due_on)
        and (case.expected_models is None or model_calls == case.expected_models)
        and replay_ok
    )
    return {
        "case": case.name,
        "passed": correct,
        "latency_ms": round(latency_ms, 3),
        "model_calls": model_calls,
        "outcome": outcome.get("status"),
        "failure_code": failure,
        "created_count": len(run["created_task_ids"]),
    }


def evaluate(repeat: int) -> dict:
    engine = create_engine(
        "sqlite+pysqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    try:
        Base.metadata.create_all(engine)
        settings = Settings(
            _env_file=None,
            chat_provider="mock",
            embedding_provider="mock",
            web_search_provider="disabled",
        )
        with (
            patch.object(KnowledgeService, "search_with_details", fixture_search),
            TestClient(create_app(settings, engine=engine)) as client,
        ):
            rows = [measure(client, case) for _ in range(repeat) for case in CASES]
    finally:
        engine.dispose()

    latencies = sorted(row["latency_ms"] for row in rows)
    return {
        "mode": "in-process HTTP / MockChat / SQLite / seeded retrieval responses",
        "unique_cases": len(CASES),
        "requests": len(rows),
        "passed": sum(row["passed"] for row in rows),
        "p50_ms": latencies[ceil(len(rows) * 0.50) - 1],
        "p95_ms": latencies[ceil(len(rows) * 0.95) - 1],
        "model_calls": sum(row["model_calls"] for row in rows),
        "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=3)
    options = parser.parse_args()
    if not 1 <= options.repeat <= 100:
        parser.error("--repeat must be between 1 and 100")
    result = evaluate(options.repeat)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["passed"] != result["requests"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
