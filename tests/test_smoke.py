import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.providers import MockEmbedding, validate_embeddings
from app.services.knowledge import CHUNK_OVERLAP, CHUNK_SIZE, split_text
from scripts.demo import run_demo


@pytest.fixture
def client():
    # 固定使用 Mock 供应商并指向测试数据库，TestClient 启动和关闭完整应用生命周期。
    settings = Settings(
        _env_file=None,
        chat_provider="mock",
        embedding_provider="mock",
        embedding_dimensions=256,
        min_similarity=0.25,
        agent_max_rounds=5,
        agent_max_tool_calls=12,
        history_turns=6,
    )
    settings.database_url = settings.test_database_url
    with TestClient(create_app(settings)) as client:
        yield client


def test_openapi_lists_demo_endpoints():
    paths = create_app().openapi()["paths"]
    assert "/documents/upload" in paths
    assert "/conversations/{conversation_id}/runs" in paths
    assert "/agent-runs/{run_id}/steps" in paths


def test_workspace_serves_html_and_assets(client):
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert 'value="direct_task"' in page.text
    assert 'id="public-lookup"' not in page.text
    assert 'id="web-search-form"' not in page.text
    assert 'name="web-provider"' not in page.text
    assert 'name="web-key"' in page.text
    for filename in ("workspace.css", "workspace.js"):
        path = f"/assets/{filename}"
        assert path in page.text
        assert client.get(path).status_code == 200
    assert client.get("/health").json() == {"status": "ok"}


def test_chunk_overlap():
    prefix = "a" * (CHUNK_SIZE - CHUNK_OVERLAP)
    overlap = "b" * CHUNK_OVERLAP
    first, second = split_text(prefix + overlap + " tail")
    assert len(first) == CHUNK_SIZE
    assert first[-CHUNK_OVERLAP:] == second[:CHUNK_OVERLAP] == overlap


def test_mock_embeddings_are_deterministic_and_normalized():
    mock = MockEmbedding(256)
    vectors = validate_embeddings(mock.embed(["发票 凭证"] * 2), 2, 256)
    assert vectors[0] == vectors[1]
    assert sum(value**2 for value in vectors[0]) == pytest.approx(1)


def test_hybrid_search_fuses_vector_and_keyword_hits(client, monkeypatch):
    query = "质谱溯源 KP-8241"
    documents = {
        "语义": "实验设备来源记录",
        "双路": "质谱溯源流程 KP-8241",
        "中文关键词": "质谱溯源归档说明",
        "编号关键词": "设备编号 kp-8241",
        "相近编号": "设备编号 KP-82410",
    }
    semantic_texts = {query, documents["语义"], documents["双路"]}

    def embed(self, texts):
        return [
            ([1.0, 0.0] if text in semantic_texts else [0.0, 1.0]) + [0.0] * 254 for text in texts
        ]

    monkeypatch.setattr(MockEmbedding, "embed", embed)
    document_ids = {}
    try:
        for title, content in documents.items():
            response = client.post("/documents", json={"title": title, "content": content})
            assert response.status_code == 201
            document_ids[title] = response.json()["id"]

        response = client.get("/documents/search", params={"q": query, "top_k": 10})
        assert response.status_code == 200
        hits = response.json()
        assert hits[0]["document_id"] == document_ids["双路"]
        assert hits[0]["citation"] == f"[D{document_ids['双路']}#R1#C0]"
        assert len(hits) == 4
        assert {hit["document_id"]: hit["similarity"] for hit in hits} == {
            document_ids["双路"]: pytest.approx(1),
            document_ids["语义"]: pytest.approx(1),
            document_ids["中文关键词"]: None,
            document_ids["编号关键词"]: None,
        }
    finally:
        for document_id in document_ids.values():
            assert client.delete(f"/documents/{document_id}").status_code == 204


def test_task_crud(client):
    created = client.post("/tasks", json={"title": "核对发票"})
    assert created.status_code == 201
    path = f"/tasks/{created.json()['id']}"
    try:
        assert client.get(path).json()["status"] == "pending"
        assert client.patch(path, json={"status": "completed"}).json()["status"] == "completed"
    finally:
        assert client.delete(path).status_code == 204
    assert client.get(path).status_code == 404


def test_reimbursement_end_to_end(client):
    # 复用演示脚本，从请求到 PostgreSQL 验证检索和任务创建。
    assert run_demo(client)["task"]["status"] == "pending"


def test_write_tool_requires_permission(client):
    # 不传 allow_write 时，检查轨迹中的拒绝原因以及本次 Run 未创建任务。
    conversation = client.post("/conversations", json={})
    assert conversation.status_code == 201
    path = f"/conversations/{conversation.json()['id']}"
    try:
        response = client.post(f"{path}/runs", json={"message": "创建待办：核对发票"})
        assert response.status_code == 201
        run = response.json()
        assert run["created_task_ids"] == []
        trace = client.get(f"/agent-runs/{run['id']}/steps").json()
        assert any(
            step["tool_name"] == "create_task" and step["error"]["code"] == "write_not_allowed"
            for step in trace
            if step["status"] == "rejected"
        )
    finally:
        assert client.delete(path).status_code == 204
