import json

import httpx
import pytest
from fastapi.testclient import TestClient
from httpx2 import HTTPStatusError
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.db import Base
from app.demo_knowledge import load_demo_documents
from app.errors import AppError
from app.main import create_app
from app.models import Document, DocumentChunk
from app.providers import MockEmbedding
from app.services.knowledge import split_text
from scripts.evaluate_rag import CASES, evaluate
from scripts.seed_knowledge import import_documents


@pytest.fixture
def demo_client():
    # 真实上传/更新/分片路由；SQLite 只验证关系数据与片段正文，不验证 pgvector 运算。
    engine = create_engine(
        "sqlite+pysqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    embeddings = MockEmbedding(256)
    try:
        with TestClient(
            create_app(Settings(_env_file=None), engine=engine, embeddings=embeddings)
        ) as client:
            yield client, engine, embeddings
    finally:
        engine.dispose()


def test_import_indexes_full_corpus_and_repeat_does_not_duplicate(demo_client):
    client, engine, _ = demo_client
    catalog = client.get("/demo-knowledge/documents")
    assert catalog.status_code == 200
    samples = load_demo_documents()
    assert len(catalog.json()) == len(samples) == 20
    original = client.post("/documents", json={"title": "我的资料", "content": "用户自己的资料"})
    assert original.status_code == 201
    assert import_documents(client) == {"created": 20}
    assert import_documents(client) == {"skipped": 20}
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Document)) == 21
        assert session.scalar(select(func.count()).select_from(DocumentChunk)) == (
            1 + sum(len(split_text(sample.content)) for sample in samples)
        )
    assert client.get(f"/documents/{original.json()['id']}").json()["content"] == "用户自己的资料"


def test_import_preserves_manual_edits_and_supports_explicit_update(demo_client):
    client, _engine, _ = demo_client
    import_documents(client)
    sample = load_demo_documents()[0]
    docs = client.get("/documents?limit=100").json()["items"]
    doc_id = next(d["id"] for d in docs if d["source_name"] == sample.source_name)
    assert (
        client.patch(f"/documents/{doc_id}", json={"content": "我手动改过，不要覆盖"}).status_code
        == 200
    )
    assert import_documents(client) == {"preserved": 1, "skipped": 19}
    assert client.get(f"/documents/{doc_id}").json()["content"] == "我手动改过，不要覆盖"
    assert import_documents(client, update=True) == {"updated": 1, "skipped": 19}
    assert client.get(f"/documents/{doc_id}").json()["content"] == sample.content


def test_partial_embedding_failure_can_resume_and_changed_profile_reindexes(demo_client):
    client, engine, embeddings = demo_client
    original_embed = embeddings.embed
    calls = 0

    def fail_on_sixth(texts):
        nonlocal calls
        calls += 1
        if calls == 6:
            raise AppError("embedding_timeout", "Injected embedding timeout", 504)
        return original_embed(texts)

    embeddings.embed = fail_on_sixth
    with pytest.raises(HTTPStatusError):
        import_documents(client)
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Document)) == 5
    embeddings.embed = original_embed
    assert import_documents(client) == {"skipped": 5, "created": 15}
    embeddings.profile = "new-demo-embedding-profile"
    assert import_documents(client) == {"reindexed": 20}
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Document)) == 20


def test_rag_annotations_resolve_to_real_corpus_chunks():
    samples = {sample.source_name: sample for sample in load_demo_documents()}
    cases = json.loads(CASES.read_text())
    assert len(cases) == 12
    assert len({case["id"] for case in cases}) == len(cases)
    for case in cases:
        for evidence in case["evidence"]:
            sample = samples[f"kp-demo-v1-{evidence['file']}"]
            assert any(evidence["text"] in chunk for chunk in split_text(sample.content))


def test_retrieval_report_exposes_missing_evidence_instead_of_claiming_answer_accuracy():
    cases = json.loads(CASES.read_text())

    def upstream(request):
        assert request.url.params["top_k"] == "10"
        case = next(c for c in cases if c["question"] == request.url.params["q"])
        evidence = case["evidence"][:1] if case["id"] == "extension_and_hotel" else case["evidence"]
        hits = [
            {
                "source_name": f"kp-demo-v1-{item['file']}",
                "excerpt": item["text"],
                "citation": f"[D{i + 1}#R1#C0]",
                "similarity": 0.9,
            }
            for i, item in enumerate(evidence)
        ]
        return httpx.Response(200, json=hits)

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(upstream)) as client:
        report = evaluate(client)
    assert report["fully_covered_cases"] == 11
    assert report["evidence_coverage"] == pytest.approx(15 / 16)
    missed = next(row for row in report["results"] if row["id"] == "extension_and_hotel")
    assert missed["missing"] == [{"file": "02_travel.md", "text": "每人每晚 420 元"}]
