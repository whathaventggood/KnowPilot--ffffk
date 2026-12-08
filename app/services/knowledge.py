import re
from dataclasses import dataclass

from sqlalchemy import Text, case, delete, func, literal, select, union_all
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Session, sessionmaker

from app.db import Vector
from app.errors import AppError
from app.models import Document, DocumentChunk
from app.providers import EmbeddingProvider, validate_embeddings
from app.schemas import (
    DocumentCreate,
    DocumentRead,
    DocumentSummary,
    DocumentUpdate,
    KnowledgeHit,
    Page,
)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
EMBEDDING_BATCH_SIZE = 16
RRF_OFFSET = 60
KEYWORD_TOKENS = re.compile(r"[\u3400-\u9fff]+|[A-Za-z0-9_]+(?:[-./][A-Za-z0-9_]+)*")


@dataclass(frozen=True)
class SearchResult:
    hits: list[KnowledgeHit]
    fallback: dict[str, str] | None = None


def keyword_patterns(query: str) -> list[str]:
    # 中文用相邻双字匹配片段，英文和编号按词匹配。转义后，查询内容按字面解释。
    patterns = {}
    for token in KEYWORD_TOKENS.findall(query.lower()):
        if "\u3400" <= token[0] <= "\u9fff":
            for index in range(max(1, len(token) - 1)):
                patterns[token[index : index + 2]] = None
        else:
            patterns[rf"(^|[^A-Za-z0-9_]){re.escape(token)}($|[^A-Za-z0-9_])"] = None
    return list(patterns)


def split_text(content: str) -> list[str]:
    # 用固定长度滑窗切正文，相邻窗口重叠 120 个字符，减少句子被切断造成的上下文缺失。
    chunks = []
    for start in range(0, len(content), CHUNK_SIZE - CHUNK_OVERLAP):
        end = start + CHUNK_SIZE
        if chunk := content[start:end].strip():
            chunks.append(chunk)
        if end >= len(content):
            break
    return chunks


def get_document(session: Session, document_id: int, *, lock: bool = False) -> Document:
    # 按主键取文档。更新或删除传 lock=True，在写事务里对同一行加锁。
    document = session.get(Document, document_id, with_for_update=lock)
    if document is None:
        raise AppError("document_not_found", "Document not found", 404)
    return document


def list_documents(
    session: Session, *, keyword: str | None, limit: int, offset: int, profile: str
) -> Page[DocumentSummary]:
    # 按标题做关键字过滤，再按 ID 倒序分页。autoescape 让用户输入的 % 和 _ 按字面匹配。
    statement = select(Document).order_by(Document.id.desc()).limit(limit).offset(offset)
    if keyword and keyword.strip():
        statement = statement.where(Document.title.icontains(keyword.strip(), autoescape=True))
    return Page(
        items=[
            DocumentSummary.model_validate(doc).model_copy(
                update={"needs_reindex": doc.embedding_profile != profile}
            )
            for doc in session.scalars(statement)
        ],
        limit=limit,
        offset=offset,
    )


def delete_document(session: Session, document_id: int) -> None:
    # 锁定后删除文档，数据库外键会级联清理对应片段。
    session.delete(get_document(session, document_id, lock=True))


class KnowledgeService:
    def __init__(
        self,
        sessions: sessionmaker[Session],
        embeddings: EmbeddingProvider,
        *,
        dimensions: int | None,
        min_similarity: float,
    ):
        self.sessions = sessions
        self.embeddings = embeddings
        self.dimensions = dimensions
        self.min_similarity = min_similarity

    def create(self, data: DocumentCreate, source_name: str | None = None) -> DocumentRead:
        # 先切片并调用 Embedding，再在一个事务中写入文档及其向量片段。
        indexed = self._prepare_chunks(data.content)
        with self.sessions.begin() as session:
            document = Document(
                **data.model_dump(),
                source_name=source_name,
                embedding_profile=self.embeddings.profile,
            )
            session.add(document)
            session.flush()
            self._add_chunks(session, document.id, indexed)
            return DocumentRead.model_validate(document)

    def update(self, document_id: int, data: DocumentUpdate) -> DocumentRead:
        return self._update(document_id, data.model_dump(exclude_unset=True))

    def reindex(self, document_id: int) -> DocumentRead:
        return self._update(document_id, {})

    def _update(self, document_id: int, changes: dict) -> DocumentRead:
        # 读取快照，在事务外生成必要的向量，再用行锁和 revision 确保写入仍针对同一版本。
        with self.sessions() as session:
            snapshot = get_document(session, document_id)
            revision = snapshot.revision
            content = changes.get("content", snapshot.content)
            reindex = (
                content != snapshot.content or snapshot.embedding_profile != self.embeddings.profile
            )
            if not changes and not reindex:
                return DocumentRead.model_validate(snapshot)

        # 关闭快照 Session 后再请求向量服务，网络等待期间不占用这次写事务。
        indexed = self._prepare_chunks(content) if reindex else None
        with self.sessions.begin() as session:
            document = get_document(session, document_id, lock=True)
            # 生成向量期间可能有其他请求先修改文档。版本变了就返回 409，让调用方重新读取。
            if document.revision != revision:
                raise AppError(
                    "document_conflict", "Document changed, retry with the latest version", 409
                )
            for field, value in changes.items():
                setattr(document, field, value)
            document.revision += 1
            # 删除旧片段与插入新片段和文档更新一起提交。一处失败则一起回滚。
            if indexed is not None:
                document.embedding_profile = self.embeddings.profile
                session.execute(
                    delete(DocumentChunk).where(DocumentChunk.document_id == document.id)
                )
                self._add_chunks(session, document.id, indexed)
            session.flush()
            session.refresh(document)
            return DocumentRead.model_validate(document)

    def search(self, session: Session, query: str, top_k: int) -> list[KnowledgeHit]:
        return self.search_with_details(session, query, top_k).hits

    def search_with_details(self, session: Session, query: str, top_k: int) -> SearchResult:
        # 调用方传入新的 Session。先取查询向量，首次执行 SQL 时才打开数据库事务。
        candidate_limit = top_k * 3
        patterns = keyword_patterns(query)
        lexical = self._keyword_hits(patterns, candidate_limit) if patterns else None
        try:
            vector = self._embed([query], self.dimensions)[0]
        except AppError as exc:
            if lexical is None or not (hits := self._fuse(session, lexical, top_k)):
                raise
            return SearchResult(hits, {"mode": "keyword_only", "code": exc.code})
        dense = self._vector_hits(vector, candidate_limit)
        ranked = union_all(dense, lexical) if lexical is not None else dense
        return SearchResult(self._fuse(session, ranked, top_k))

    @staticmethod
    def _fuse(session: Session, ranked_hits, top_k: int) -> list[KnowledgeHit]:
        # 每路候选按名次计分。同一片段被两路命中时得分相加，在一个 SQL 语句中完成融合。
        ranked = ranked_hits.subquery()
        fused = (
            select(
                ranked.c.chunk_id,
                func.sum(1.0 / (RRF_OFFSET + ranked.c.position)).label("score"),
                func.max(ranked.c.similarity).label("similarity"),
            )
            .group_by(ranked.c.chunk_id)
            .subquery()
        )
        statement = (
            select(
                Document.id.label("document_id"),
                Document.title,
                Document.source_name,
                Document.revision,
                DocumentChunk.chunk_index,
                DocumentChunk.content.label("excerpt"),
                fused.c.similarity,
            )
            .select_from(fused)
            .join(DocumentChunk, DocumentChunk.id == fused.c.chunk_id)
            .join(Document, Document.id == DocumentChunk.document_id)
            .order_by(fused.c.score.desc(), Document.id, DocumentChunk.chunk_index)
            .limit(top_k)
        )
        return [
            KnowledgeHit(
                **row,
                citation=f"[D{row.document_id}#R{row.revision}#C{row.chunk_index}]",
            )
            for row in session.execute(statement).mappings()
        ]

    def _vector_hits(self, vector: list[float], limit: int):
        # 只有使用同一模型且同维的向量才可比较，其他文档仍可通过正文关键词命中。
        distance = case(
            (
                func.vector_dims(DocumentChunk.embedding) == len(vector),
                func.cosine_distance(DocumentChunk.embedding, literal(vector, type_=Vector())),
            ),
            else_=None,
        )
        scored = (
            select(
                DocumentChunk.id.label("chunk_id"),
                Document.id.label("document_id"),
                DocumentChunk.chunk_index,
                (1.0 - distance).label("similarity"),
            )
            .join(DocumentChunk, DocumentChunk.document_id == Document.id)
            .where(Document.embedding_profile == self.embeddings.profile)
            .subquery()
        )
        order = (scored.c.similarity.desc(), scored.c.document_id, scored.c.chunk_index)
        return (
            select(
                scored.c.chunk_id,
                func.row_number().over(order_by=order).label("position"),
                scored.c.similarity,
            )
            .where(scored.c.similarity >= self.min_similarity)
            .order_by(*order)
            .limit(limit)
        )

    @staticmethod
    def _keyword_hits(patterns: list[str], limit: int):
        terms = func.unnest(literal(patterns, type_=ARRAY(Text()))).column_valued("term")
        matched = (
            select(func.count())
            .where(DocumentChunk.content.op("~*")(terms))
            .correlate(DocumentChunk)
            .scalar_subquery()
        )
        scored = select(
            DocumentChunk.id.label("chunk_id"),
            DocumentChunk.document_id,
            DocumentChunk.chunk_index,
            matched.label("matches"),
        ).subquery()
        order = (scored.c.matches.desc(), scored.c.document_id, scored.c.chunk_index)
        return (
            select(
                scored.c.chunk_id,
                func.row_number().over(order_by=order).label("position"),
                literal(None).label("similarity"),
            )
            .where(scored.c.matches > 0)
            .order_by(*order)
            .limit(limit)
        )

    def _embed(self, texts: list[str], dimensions: int | None) -> list[list[float]]:
        # 调用供应商后检查向量数量、维度和数值，并统一归一化。
        return validate_embeddings(self.embeddings.embed(texts), len(texts), dimensions)

    def _prepare_chunks(self, content: str) -> list[tuple[str, list[float]]]:
        # 按批次生成向量并和原片段配对。首批确定维度后，后续批次沿用相同维度。
        chunks = split_text(content)
        vectors = []
        dimensions = self.dimensions
        for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
            batch = self._embed(chunks[start : start + EMBEDDING_BATCH_SIZE], dimensions)
            dimensions = len(batch[0])
            vectors.extend(batch)
        return list(zip(chunks, vectors, strict=True))

    @staticmethod
    def _add_chunks(
        session: Session, document_id: int, indexed: list[tuple[str, list[float]]]
    ) -> None:
        # 按顺序给片段编号并写入当前事务，编号也用于生成回答里的引用。
        session.add_all(
            DocumentChunk(
                document_id=document_id, chunk_index=index, content=chunk, embedding=vector
            )
            for index, (chunk, vector) in enumerate(indexed)
        )
        session.flush()
