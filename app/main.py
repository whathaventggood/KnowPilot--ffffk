from contextlib import ExitStack, asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import sessionmaker

from app.agent.events import RunEventBroker
from app.agent.graph import Agent
from app.agent.store import RunStore
from app.agent.tools import Redactor, ToolExecutor, build_registry
from app.config import Settings
from app.errors import AppError
from app.mock_chat import MockChat
from app.model_settings import ModelSettings
from app.providers import (
    ChatProvider,
    EmbeddingProvider,
    MockEmbedding,
    OpenAIChat,
    OpenAIEmbedding,
)
from app.routes import router
from app.runtime import Runtime, RuntimePool
from app.services.knowledge import KnowledgeService
from app.services.web_search import WEB_SEARCH_CLIENTS, WebSearchProvider


def create_app(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
    chat: ChatProvider | None = None,
    embeddings: EmbeddingProvider | None = None,
    web_search: WebSearchProvider | None = None,
    model_settings_path: Path | None = None,
) -> FastAPI:
    # 应用工厂。生产启动从配置装配依赖，测试可传入自己的引擎或模型供应商。
    if settings is None and model_settings_path is None:
        model_settings_path = Path.cwd() / ".knowpilot-models.json"
    settings = settings or Settings()

    def build(
        sessions: sessionmaker,
        active: Settings,
        cleanup: ExitStack,
        events: RunEventBroker,
    ) -> Runtime:
        chat_provider = chat
        if chat_provider is None:
            if active.chat_provider == "openai":
                real_chat = OpenAIChat(active)
                cleanup.callback(real_chat.close)
                chat_provider = real_chat
            else:
                chat_provider = MockChat()

        embedding_provider = embeddings
        if embedding_provider is None:
            if active.embedding_provider == "openai":
                real_embeddings = OpenAIEmbedding(active)
                cleanup.callback(real_embeddings.close)
                embedding_provider = real_embeddings
            else:
                embedding_provider = MockEmbedding(active.embedding_dimensions or 256)

        knowledge = KnowledgeService(
            sessions,
            embedding_provider,
            dimensions=active.embedding_dimensions,
            min_similarity=active.min_similarity,
        )
        search_provider = web_search
        if search_provider is None and (
            search_client := WEB_SEARCH_CLIENTS.get(active.web_search_provider)
        ):
            configured_search = search_client(active)
            cleanup.callback(configured_search.close)
            search_provider = configured_search
        store = RunStore(sessions, active.history_turns, lease_seconds=active.agent_lease_seconds)
        redactor = Redactor(
            [
                secret.get_secret_value()
                for secret in (
                    active.chat_api_key,
                    active.embedding_api_key,
                    active.web_search_api_key,
                )
                if secret is not None
            ]
        )
        tools = ToolExecutor(build_registry(knowledge, search_provider), store, redactor)
        return Runtime(
            sessions, knowledge, Agent(chat_provider, tools, store, active, events=events)
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 应用启动时共享连接池、模型客户端和 Service，退出时由 ExitStack 清理应用自行创建的资源。
        with ExitStack() as cleanup:
            db = engine
            if db is None:
                db = create_engine(
                    settings.database_url,
                    pool_pre_ping=True,
                    hide_parameters=True,
                    connect_args={"connect_timeout": 5},
                )
                cleanup.callback(db.dispose)
            # Engine 持有连接池。这里创建的是 Session 工厂，各次请求或工具调用再按需创建 Session。
            sessions = sessionmaker(db)

            models = ModelSettings(settings, model_settings_path)
            events = RunEventBroker()
            # 新进程接管数据库：上一个进程遗留的 running 一律按异常中断收尾。
            recovery = RunStore(
                sessions, settings.history_turns, lease_seconds=settings.agent_lease_seconds
            )
            app.state.recovered_runs = recovery.recover_interrupted()
            pool = RuntimePool(
                lambda active, resources: build(sessions, active, resources, events),
                models.current,
            )
            cleanup.callback(pool.close)
            app.state.models = models
            app.state.events = events
            app.state.runtime_pool = pool
            yield

    app = FastAPI(title="KnowPilot", version="0.1.0", lifespan=lifespan)
    web_dir = Path(__file__).resolve().parent / "web"
    app.mount("/assets", StaticFiles(directory=web_dir), name="assets")

    @app.get("/", include_in_schema=False)
    def workspace() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        # 将 Service 抛出的业务错误统一转换成 HTTP 状态码和 JSON 错误详情。
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail()})

    @app.exception_handler(RequestValidationError)
    async def handle_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        if request.url.path.startswith("/model-settings"):
            return JSONResponse(
                status_code=422,
                content={
                    "detail": {
                        "code": "invalid_model_settings",
                        "message": "模型设置字段格式有误。",
                    }
                },
            )
        return await request_validation_exception_handler(request, exc)

    app.include_router(router)
    return app
