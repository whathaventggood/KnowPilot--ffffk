from collections.abc import Iterator
from pathlib import PurePosixPath
from typing import Annotated
from uuid import UUID

from anyio import sleep
from fastapi import APIRouter, Depends, File, Form, Path, Query, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from app.errors import AppError
from app.model_settings import Channel, ModelsInput, ModelsRead, test_models
from app.runtime import Runtime
from app.schemas import (
    MAX_DOCUMENT_CHARS,
    ConversationCreate,
    ConversationRead,
    DocumentCreate,
    DocumentRead,
    DocumentSummary,
    DocumentUpdate,
    KnowledgeHit,
    MessageRead,
    Page,
    RunCreate,
    RunRead,
    StepRead,
    TaskCreate,
    TaskRead,
    TaskStatus,
    TaskUpdate,
)
from app.services import conversations, knowledge, tasks

router = APIRouter()


def runtime(request: Request) -> Iterator[Runtime]:
    with request.app.state.runtime_pool.use() as active:
        yield active


def require_local_settings(request: Request, response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"
    loopback = {"localhost", "127.0.0.1", "::1"}
    origin = request.headers.get("origin")
    if (
        request.client is None
        or request.client.host not in loopback
        or request.url.hostname not in loopback
        or (origin is not None and origin != str(request.base_url).rstrip("/"))
    ):
        raise AppError("local_settings_only", "请从本机 KnowPilot 页面配置模型。", 403)


@router.get("/model-settings", tags=["settings"], dependencies=[Depends(require_local_settings)])
def read_model_settings(request: Request) -> ModelsRead:
    models = request.app.state.models
    with models.lock:
        return models.public(models.current)


@router.put("/model-settings", tags=["settings"], dependencies=[Depends(require_local_settings)])
def save_model_settings(data: ModelsInput, request: Request) -> ModelsRead:
    models = request.app.state.models
    with models.lock:
        candidate = models.resolve(data, models.current)
        request.app.state.runtime_pool.replace(candidate, models.save)
        return models.public(candidate)


@router.post(
    "/model-settings/test", tags=["settings"], dependencies=[Depends(require_local_settings)]
)
def check_model_settings(
    data: ModelsInput, request: Request, channel: Channel | None = None
) -> dict[str, str]:
    models = request.app.state.models
    with models.lock:
        candidate = models.resolve(data, models.current, channel)
    return test_models(candidate, channel)


App = Annotated[Runtime, Depends(runtime)]
Id = Annotated[int, Path(ge=1, le=2_147_483_647)]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0, le=2_147_483_647)]


@router.get("/health", tags=["service"])
def health() -> dict[str, str]:
    # 探测 API 进程是否能响应请求。
    return {"status": "ok"}


@router.post("/documents", tags=["documents"], status_code=201)
def create_document(data: DocumentCreate, app: App) -> DocumentRead:
    # 接收 JSON 文档数据，由知识库 Service 完成索引与提交。
    return app.knowledge.create(data)


@router.post("/documents/upload", tags=["documents"], status_code=201)
def upload_document(
    app: App,
    file: Annotated[UploadFile, File()],
    title: Annotated[str | None, Form(max_length=160)] = None,
) -> DocumentRead:
    # 接收 multipart 文件。先校验大小和编码，再构造与 JSON 创建接口共用的请求模型。
    filename = PurePosixPath((file.filename or "").replace("\\", "/")).name
    file_format = {".txt": "text", ".md": "markdown", ".markdown": "markdown"}.get(
        PurePosixPath(filename).suffix.lower()
    )
    if not file_format or not filename or len(filename) > 255 or "\x00" in filename:
        raise AppError("unsupported_file", "Upload a UTF-8 .txt, .md, or .markdown file", 415)
    # UTF-8 每字符最多四个字节，额外三个字节用于 BOM。再多读一个字节来检测超限。
    max_bytes = MAX_DOCUMENT_CHARS * 4 + 3
    raw = file.file.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise AppError("file_too_large", "The document is too long", 413)
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise AppError("invalid_encoding", "The document must be UTF-8", 422) from None
    if len(content) > MAX_DOCUMENT_CHARS:
        raise AppError("file_too_large", "The document is too long", 413)
    try:
        data = DocumentCreate(
            title=title if title is not None else PurePosixPath(filename).stem[:160],
            content=content,
            format=file_format,
        )
    except ValidationError:
        raise AppError(
            "invalid_document", "The document title or content is invalid", 422
        ) from None
    return app.knowledge.create(data, source_name=filename)


@router.get("/documents", tags=["documents"])
def list_documents(
    app: App,
    keyword: Annotated[str | None, Query(max_length=160)] = None,
    limit: Limit = 20,
    offset: Offset = 0,
) -> Page[DocumentSummary]:
    # 建立本次读取的 Session，转发标题过滤与分页参数。
    if keyword and "\x00" in keyword:
        raise AppError("invalid_keyword", "The keyword must be valid text", 422)
    with app.sessions() as session:
        return knowledge.list_documents(
            session,
            keyword=keyword,
            limit=limit,
            offset=offset,
            profile=app.knowledge.embeddings.profile,
        )


@router.get("/documents/search", tags=["documents"])
def search_knowledge(
    app: App,
    q: Annotated[str, Query(min_length=1, max_length=1000)],
    top_k: Annotated[int, Query(ge=1, le=10)] = 5,
) -> list[KnowledgeHit]:
    # 校验问题后，调用 Agent 工具也使用的知识检索 Service。
    if not q.strip() or "\x00" in q:
        raise AppError("invalid_query", "The search query must contain valid text", 422)
    with app.sessions() as session:
        return app.knowledge.search(session, q.strip(), top_k)


@router.get("/documents/{document_id}", tags=["documents"])
def get_document(document_id: Id, app: App) -> DocumentRead:
    # 按主键读取完整文档，包括正文。
    with app.sessions() as session:
        return DocumentRead.model_validate(knowledge.get_document(session, document_id))


@router.patch("/documents/{document_id}", tags=["documents"])
def update_document(document_id: Id, data: DocumentUpdate, app: App) -> DocumentRead:
    # 文档更新自己分阶段管理事务与模型调用，路由直接委托给 Service。
    return app.knowledge.update(document_id, data)


@router.post("/documents/{document_id}/reindex", tags=["documents"])
def reindex_document(document_id: Id, app: App) -> DocumentRead:
    return app.knowledge.reindex(document_id)


@router.delete("/documents/{document_id}", tags=["documents"], status_code=204)
def delete_document(document_id: Id, app: App) -> Response:
    # 删除文档和级联关联行，事务退出成功后返回 204。
    with app.sessions.begin() as session:
        knowledge.delete_document(session, document_id)
    return Response(status_code=204)


@router.post("/tasks", tags=["tasks"], status_code=201)
def create_task(data: TaskCreate, app: App) -> TaskRead:
    # HTTP 路由负责提交事务，创建工具也复用同一 Service。
    with app.sessions.begin() as session:
        return tasks.create_task(session, data)


@router.get("/tasks", tags=["tasks"])
def list_tasks(
    app: App,
    status: TaskStatus | None = None,
    limit: Limit = 20,
    offset: Offset = 0,
) -> Page[TaskRead]:
    # 转发状态和分页条件，返回统一的 Page 结构。
    with app.sessions() as session:
        return tasks.list_tasks(session, status=status, limit=limit, offset=offset)


@router.get("/tasks/{task_id}", tags=["tasks"])
def get_task(task_id: Id, app: App) -> TaskRead:
    # 把查到的 ORM 对象转成 TaskRead 响应。
    with app.sessions() as session:
        return TaskRead.model_validate(tasks.get_task(session, task_id))


@router.patch("/tasks/{task_id}", tags=["tasks"])
def update_task(task_id: Id, data: TaskUpdate, app: App) -> TaskRead:
    # 开启写事务，Service 在事务内锁定记录并应用部分更新。
    with app.sessions.begin() as session:
        return tasks.update_task(session, task_id, data)


@router.delete("/tasks/{task_id}", tags=["tasks"], status_code=204)
def delete_task(task_id: Id, app: App) -> Response:
    # 在事务提交后返回无响应体的 204。
    with app.sessions.begin() as session:
        tasks.delete_task(session, task_id)
    return Response(status_code=204)


@router.post("/conversations", tags=["conversations"], status_code=201)
def create_conversation(data: ConversationCreate, app: App) -> ConversationRead:
    # 创建并提交一个可供后续 Agent 运行使用的会话。
    with app.sessions.begin() as session:
        return conversations.create_conversation(session, data)


@router.get("/conversations", tags=["conversations"])
def list_conversations(app: App, limit: Limit = 20, offset: Offset = 0) -> Page[ConversationRead]:
    # 读取会话列表，分页参数由 FastAPI 统一校验。
    with app.sessions() as session:
        return conversations.list_conversations(session, limit=limit, offset=offset)


@router.get("/conversations/{conversation_id}", tags=["conversations"])
def get_conversation(conversation_id: Id, app: App) -> ConversationRead:
    # 返回某一个会话的基本信息。
    with app.sessions() as session:
        return ConversationRead.model_validate(
            conversations.get_conversation(session, conversation_id)
        )


@router.get("/conversations/{conversation_id}/messages", tags=["conversations"])
def list_messages(
    conversation_id: Id,
    app: App,
    limit: Limit = 20,
    offset: Offset = 0,
) -> Page[MessageRead]:
    # 按会话读取用户与助手消息，模型调用和工具轨迹走独立接口。
    with app.sessions() as session:
        return conversations.list_messages(session, conversation_id, limit=limit, offset=offset)


@router.delete("/conversations/{conversation_id}", tags=["conversations"], status_code=204)
def delete_conversation(conversation_id: Id, app: App) -> Response:
    # 在写事务内删除会话。若仍有运行，Service 会返回 409。
    with app.sessions.begin() as session:
        conversations.delete_conversation(session, conversation_id)
    return Response(status_code=204)


@router.post("/conversations/{conversation_id}/runs", tags=["agent"], status_code=201)
def run_agent(conversation_id: Id, data: RunCreate, app: App) -> RunRead:
    # 同步等待一轮 Agent 执行。201 表示 Run 已创建，执行结果以响应中的 status 为准。
    return app.agent.run(conversation_id, data)


@router.get("/agent-runs/{run_id}", tags=["agent"])
def get_run(run_id: Id, app: App) -> RunRead:
    # 读取运行状态、答案、引用和实际创建的任务 ID。
    return app.agent.store.get(run_id)


@router.get("/conversations/{conversation_id}/runs/by-request/{request_id}", tags=["agent"])
def get_run_by_request(conversation_id: Id, request_id: UUID, app: App) -> RunRead:
    return app.agent.store.get_request(conversation_id, str(request_id))


@router.get("/conversations/{conversation_id}/runs/by-request/{request_id}/events", tags=["agent"])
def stream_run_events(conversation_id: Id, request_id: UUID, request: Request) -> StreamingResponse:
    def read_run() -> RunRead | None:
        with request.app.state.runtime_pool.use() as active:
            try:
                return active.agent.store.get_request(conversation_id, str(request_id))
            except AppError as exc:
                if exc.code != "run_not_found":
                    raise
                return None

    async def events():
        yield ": connected\n\n"
        previous_sequence = None
        for tick in range(240):
            result = await run_in_threadpool(read_run)
            if result and result.status != "running":
                yield f"event: done\ndata: {result.model_dump_json()}\n\n"
                return
            if result and result.latest_step and result.latest_step.sequence != previous_sequence:
                previous_sequence = result.latest_step.sequence
                yield f"event: progress\ndata: {result.latest_step.model_dump_json()}\n\n"
            elif tick and tick % 20 == 0:
                yield ": keep-alive\n\n"
            if result is None and tick >= 20:
                break
            await sleep(0.75)
        yield "event: stream_end\ndata: {}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/agent-runs/{run_id}/steps", tags=["agent"])
def list_steps(run_id: Id, app: App) -> list[StepRead]:
    # 按序返回模型调用和工具执行明细，用于复盘一次 Run。
    return app.agent.store.steps(run_id)
