"""Bundled fictional documents; importing them uses the normal document API."""

from pathlib import Path

from app.schemas import DocumentCreate

CORPUS_DIR = Path(__file__).resolve().parents[1] / "examples" / "knowledge"


class DemoDocument(DocumentCreate):
    source_name: str


def load_demo_documents() -> list[DemoDocument]:
    documents = []
    for path in sorted(CORPUS_DIR.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        title = content.splitlines()[0].removeprefix("# ")
        documents.append(
            DemoDocument(
                title=f"{title}（演示）",
                content=content,
                format="markdown",
                source_name=f"kp-demo-v1-{path.name}",
            )
        )
    if not documents:
        raise RuntimeError("Bundled demo documents are missing")
    return documents
