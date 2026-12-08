import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr

from app.agent.graph import Agent
from app.config import Settings, WebSearchProviderName
from app.errors import AppError
from app.providers import OpenAIChat, OpenAIEmbedding, validate_embeddings
from app.schemas import Input
from app.services.web_search import BAIDU_SEARCH_URL, WEB_SEARCH_CLIENTS

Channel = Literal["chat", "embedding", "web_search"]
Provider = Literal["mock", "openai"]


class ModelInput(Input):
    provider: Provider
    base_url: str = Field(max_length=500)
    model: str = Field(max_length=160)
    api_key: SecretStr | None = Field(default=None, max_length=512)


class WebSearchInput(Input):
    provider: WebSearchProviderName = "disabled"
    api_key: SecretStr | None = Field(default=None, max_length=512)
    limit: int = Field(default=5, ge=1, le=10)
    timeout_seconds: float = Field(default=12, ge=1, le=45)


class ModelsInput(Input):
    chat: ModelInput
    embedding: ModelInput
    reuse_chat_key: bool = False
    web_search: WebSearchInput | None = None


class ModelRead(Input):
    provider: Provider
    base_url: str
    model: str
    has_api_key: bool


class WebSearchRead(Input):
    provider: WebSearchProviderName
    base_url: str = BAIDU_SEARCH_URL
    has_api_key: bool
    limit: int
    timeout_seconds: float


class ModelsRead(Input):
    chat: ModelRead
    embedding: ModelRead
    web_search: WebSearchRead


def _web_channel(current: Settings, data: WebSearchInput | None) -> dict:
    if data is None:
        return {
            "web_search_provider": current.web_search_provider,
            "web_search_api_key": current.web_search_api_key,
            "web_search_limit": current.web_search_limit,
            "web_search_timeout_seconds": current.web_search_timeout_seconds,
        }
    key = data.api_key
    if key is None and data.provider == current.web_search_provider:
        key = current.web_search_api_key
    if data.provider != "disabled" and (not key or not key.get_secret_value().strip()):
        label = "百度千帆" if data.provider == "baidu" else "Tavily"
        raise AppError("web_key_required", f"请填写{label} API Key。", 422)
    return {
        "web_search_provider": data.provider,
        "web_search_api_key": key,
        "web_search_limit": data.limit,
        "web_search_timeout_seconds": data.timeout_seconds,
    }


def normalized_url(raw: str) -> str:
    url = raw.strip().rstrip("/")
    try:
        parts = urlsplit(url)
        if parts.port is not None and parts.port == 0:
            raise ValueError
    except ValueError:
        raise AppError("invalid_model_url", "请输入有效的模型 API 地址。", 422) from None
    local = parts.hostname in {"localhost", "127.0.0.1", "::1"}
    if (
        (parts.scheme != "https" and not (local and parts.scheme == "http"))
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or any(char.isspace() or char in "\\?#" for char in url)
    ):
        raise AppError("invalid_model_url", "请填写 HTTPS Base URL，本地模型可使用 HTTP。", 422)
    return url


def _channel(
    current: Settings, name: Channel, value: ModelInput, shared=None, *, require_model=True
) -> dict:
    url = value.base_url.strip().rstrip("/") or getattr(current, f"{name}_base_url")
    model = value.model.strip()
    key = value.api_key or shared
    if value.provider == "openai":
        url = normalized_url(url)
        if not key and url == getattr(current, f"{name}_base_url").rstrip("/"):
            key = getattr(current, f"{name}_api_key")
        if (require_model and not model) or not key or not key.get_secret_value().strip():
            raise AppError(
                "incomplete_model",
                "请为实际使用的模型填写名称和 API Key。切换地址时需重新填写密钥。",
                422,
            )
    return {
        f"{name}_provider": value.provider,
        f"{name}_base_url": url,
        f"{name}_model": model or None,
        f"{name}_api_key": key if value.provider == "openai" else None,
    }


class ModelSettings:
    def __init__(self, defaults: Settings, path: Path | None):
        self.defaults = defaults
        self.path = path
        self.lock = RLock()
        self.current = defaults
        if path is not None and path.exists():
            saved = ModelsInput.model_validate_json(path.read_bytes())
            self.current = self.resolve(saved, defaults)

    def resolve(
        self, data: ModelsInput, current: Settings, channel: Channel | None = None
    ) -> Settings:
        if channel == "chat":
            return current.model_copy(update=_channel(current, "chat", data.chat))
        if channel == "web_search":
            return current.model_copy(update=_web_channel(current, data.web_search))
        shared = None
        reuse_key = data.reuse_chat_key and data.embedding.provider == "openai"
        chat = (
            _channel(current, "chat", data.chat, require_model=channel is None)
            if channel is None or reuse_key
            else {}
        )
        if reuse_key:
            embedding_url = normalized_url(data.embedding.base_url or current.embedding_base_url)
            if chat["chat_provider"] != "openai" or embedding_url != chat["chat_base_url"]:
                raise AppError(
                    "different_model_url", "复用密钥要求两个服务使用同一个 Base URL。", 422
                )
            shared = chat["chat_api_key"]
        embedding = _channel(current, "embedding", data.embedding, shared)
        # Web 设置中的模型推断返回维度，避免沿用 .env 中另一个模型的维度。
        if (
            embedding["embedding_base_url"],
            embedding["embedding_model"],
            embedding["embedding_provider"],
        ) != (
            self.defaults.embedding_base_url.rstrip("/"),
            self.defaults.embedding_model,
            self.defaults.embedding_provider,
        ):
            embedding["embedding_dimensions"] = None
        else:
            embedding["embedding_dimensions"] = self.defaults.embedding_dimensions
        if channel == "embedding":
            return current.model_copy(update=embedding)
        return self.defaults.model_copy(
            update={**chat, **embedding, **_web_channel(current, data.web_search)}
        )

    @staticmethod
    def public(settings: Settings) -> ModelsRead:
        result = {}
        for name in ("chat", "embedding"):
            result[name] = ModelRead(
                provider=getattr(settings, f"{name}_provider"),
                base_url=getattr(settings, f"{name}_base_url"),
                model=getattr(settings, f"{name}_model") or "",
                has_api_key=bool(getattr(settings, f"{name}_api_key")),
            )
        search_client = WEB_SEARCH_CLIENTS.get(settings.web_search_provider)
        return ModelsRead(
            **result,
            web_search=WebSearchRead(
                provider=settings.web_search_provider,
                base_url=search_client.endpoint if search_client else BAIDU_SEARCH_URL,
                has_api_key=bool(settings.web_search_api_key),
                limit=settings.web_search_limit,
                timeout_seconds=settings.web_search_timeout_seconds,
            ),
        )

    def save(self, settings: Settings) -> None:
        if self.path is not None:
            data = {}
            for name, value in self.public(settings).model_dump().items():
                value.pop("has_api_key")
                if name == "web_search":
                    value.pop("base_url")
                key = getattr(settings, f"{name}_api_key")
                data[name] = {**value, "api_key": key.get_secret_value() if key else None}
            temp_path = None
            try:
                with NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as temp:
                    temp_path = Path(temp.name)
                    json.dump(data, temp, ensure_ascii=False)
                temp_path.replace(self.path)
            except OSError:
                raise AppError(
                    "model_settings_save_failed", "无法保存模型配置，请检查项目目录权限。", 500
                ) from None
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
        self.current = settings


def test_models(settings: Settings, channel: Channel | None = None) -> dict[str, str]:
    result = {}
    with ExitStack() as cleanup:
        search_client = WEB_SEARCH_CLIENTS.get(settings.web_search_provider)
        if channel == "web_search" or (channel is None and search_client):
            if search_client is None:
                return {"web_search": "未启用"}
            web = search_client(settings)
            cleanup.callback(web.close)
            web.search("百度智能云官网")
            result["web_search"] = "连接通过"
            if channel == "web_search":
                return result
        if channel != "embedding" and settings.chat_provider == "openai":
            chat = OpenAIChat(settings)
            cleanup.callback(chat.close)
            tool = {
                "type": "function",
                "function": {
                    "name": "connection_check",
                    "description": "Check function calling",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            reply = chat.complete(
                [
                    {
                        "role": "user",
                        "content": "Call the connection_check tool now. Do not answer with text.",
                    }
                ],
                [tool],
            )
            Agent._validate_reply(reply)
            if not any(call.name == "connection_check" for call in reply.tool_calls):
                raise AppError(
                    "tool_call_unavailable",
                    "对话模型未返回工具调用，请更换支持 Function Calling 的模型。",
                    422,
                )
            result["chat"] = "工具调用通过"
        elif channel != "embedding":
            result["chat"] = "Mock"
        if channel != "chat" and settings.embedding_provider == "openai":
            embedding = OpenAIEmbedding(settings)
            cleanup.callback(embedding.close)
            vectors = validate_embeddings(
                embedding.embed(["连接测试"]), 1, settings.embedding_dimensions
            )
            result["embedding"] = f"连接通过（{len(vectors[0])} 维）"
        elif channel != "chat":
            result["embedding"] = "Mock"
    return result
