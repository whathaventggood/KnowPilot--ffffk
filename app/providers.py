import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from app.config import Settings
from app.errors import AppError

if TYPE_CHECKING:
    from openai import OpenAI

MODEL_RESPONSE_ERROR = "The model returned an invalid response"
EMBEDDING_RESPONSE_ERROR = "The embedding provider returned invalid vectors"


@dataclass(frozen=True)
class ToolCall:
    # 模型提出的一次工具调用。arguments 仍是 JSON 字符串，到工具执行器再校验。
    id: str
    name: str
    arguments: str


@dataclass
class ChatReply:
    # 统一真实模型和 Mock 的回复形状，Agent 从中区分普通文本和工具调用。
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] | None = None
    reasoning_content: str | None = None


class ChatProvider(Protocol):
    # 用结构化接口约定聊天供应商需要实现的方法，便于切换真实模型和确定性 Mock。
    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ChatReply: ...


class EmbeddingProvider(Protocol):
    # 约定向量接口及配置指纹。指纹用于避免检索时混用不同模型产生的向量。
    profile: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _client(base_url, key, model, timeout, purpose) -> "OpenAI":
    # 创建带超时的 OpenAI 兼容客户端。关闭 SDK 自动重试，使请求失败直接进入上层错误处理。
    if not key or not model:
        raise ValueError(f"{purpose} provider requires a model name and API key")
    from openai import OpenAI

    return OpenAI(base_url=base_url, api_key=key.get_secret_value(), timeout=timeout, max_retries=0)


def _provider_error(code: str, channel: str, upstream_status: int | None) -> AppError:
    # Only surface the status and curated hints. Providers can echo sensitive request data.
    hints = {
        400: "检查模型 ID 和接口类型。",
        401: "检查 API Key 是否正确或已失效。",
        402: "检查账户余额。",
        403: "检查账号或 API Key 是否有权限调用该模型。",
        404: "检查 Base URL 和模型 ID。",
        422: "检查模型 ID 和接口类型。",
        429: "检查额度或调用频率，稍后重试。",
        503: "上游服务暂时不可用，可能是模型过载。请稍后重试或换一个同类模型。",
        504: "上游服务响应超时。请稍后重试。",
    }
    status = f"上游 HTTP {upstream_status}" if upstream_status is not None else "无法连接上游"
    hint = hints.get(upstream_status, "检查网络或供应商服务状态后重试。")
    if code == "embedding_error" and upstream_status in {400, 404, 422}:
        hint += "此处需要支持 Embeddings 的模型，不能填写对话模型。"
    return AppError(code, f"{channel}请求失败（{status}）。{hint}", 502)


class OpenAIChat:
    def __init__(self, settings: Settings):
        self.model = settings.chat_model
        self.client = _client(
            settings.chat_base_url,
            settings.chat_api_key,
            self.model,
            settings.chat_timeout_seconds,
            "Chat",
        )

    def complete(self, messages, tools) -> ChatReply:
        # 发送 Function Calling 请求并解析工具调用、文本和用量，转换为项目自己的 ChatReply。
        from openai import APIError, APITimeoutError

        try:
            options = {"tools": tools, "tool_choice": "auto"} if tools else {}
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, **options
            )
        except APITimeoutError:
            raise AppError("model_timeout", "The chat model timed out", 504) from None
        except APIError as exc:
            raise _provider_error(
                "model_error", "对话模型", getattr(exc, "status_code", None)
            ) from None

        try:
            message = response.choices[0].message
            calls = []
            for call in message.tool_calls or []:
                if call.type != "function":
                    raise ValueError("Unsupported tool call type")
                calls.append(ToolCall(call.id, call.function.name, call.function.arguments))
            usage = None
            if response.usage:
                usage = {
                    key: value
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                    if isinstance(value := getattr(response.usage, key, None), int) and value >= 0
                } or None
            return ChatReply(
                message.content, calls, usage, getattr(message, "reasoning_content", None)
            )
        except (AttributeError, IndexError, TypeError, ValueError):
            raise AppError("invalid_model_response", MODEL_RESPONSE_ERROR, 502) from None

    def close(self) -> None:
        self.client.close()


class OpenAIEmbedding:
    def __init__(self, settings: Settings):
        # 使用独立的 Embedding 配置。端点与模型名共同决定此供应商的索引指纹。
        self.model = settings.embedding_model
        self.client = _client(
            settings.embedding_base_url,
            settings.embedding_api_key,
            self.model,
            settings.embedding_timeout_seconds,
            "Embedding",
        )
        profile = f"{settings.embedding_base_url.rstrip('/')}:{self.model}"
        self.profile = hashlib.sha256(profile.encode()).hexdigest()

    def embed(self, texts: list[str]) -> list[list[float]]:
        # 批量向量化文本，依据供应商返回的 index 恢复输入顺序，并检查是否有缺项或重复。
        from openai import APIError, APITimeoutError

        try:
            response = self.client.embeddings.create(
                model=self.model, input=texts, encoding_format="float"
            )
        except APITimeoutError:
            raise AppError("embedding_timeout", "The embedding provider timed out", 504) from None
        except APIError as exc:
            raise _provider_error(
                "embedding_error", "向量模型", getattr(exc, "status_code", None)
            ) from None

        try:
            rows = sorted(response.data, key=lambda row: row.index)
            if [row.index for row in rows] != list(range(len(texts))):
                raise ValueError("Invalid response indices")
            return [row.embedding for row in rows]
        except (AttributeError, TypeError, ValueError):
            raise AppError("invalid_embedding", EMBEDDING_RESPONSE_ERROR, 502) from None

    def close(self) -> None:
        self.client.close()


def validate_embeddings(
    vectors: Sequence[Sequence[float]], count: int, expected_dimensions: int | None
) -> list[list[float]]:
    # 校验向量数量和维度，再拒绝非有限数或零向量，并把有效向量归一化。
    try:
        if len(vectors) != count:
            raise ValueError("Wrong number of vectors")
        dimension = expected_dimensions or len(vectors[0])
        if not 1 <= dimension <= 16_000:
            raise ValueError("Unsupported vector dimensions")
        validated = []
        for vector in vectors:
            if len(vector) != dimension:
                raise ValueError("Inconsistent vector dimensions")
            values = [float(value) for value in vector]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Non-finite value")
            norm = math.hypot(*values)
            if not norm or not math.isfinite(norm):
                raise ValueError("Invalid vector norm")
            validated.append([value / norm for value in values])
        return validated
    except (IndexError, OverflowError, TypeError, ValueError):
        raise AppError("invalid_embedding", EMBEDDING_RESPONSE_ERROR, 502) from None


class MockEmbedding:
    """Deterministic lexical features for tests and the local demo."""

    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions
        self.profile = hashlib.sha256(f"mock-lexical-v1:{dimensions}".encode()).hexdigest()

    def embed(self, texts: list[str]) -> list[list[float]]:
        # 把词和字符二元组稳定地映射到向量桶。相同输入可复现结果，用于本地检索演示。
        vectors = []
        for text in texts:
            terms = re.findall(r"[^\W_]+", text.casefold())
            tokens = []
            for term in terms:
                if term.isascii() or len(term) == 1:
                    tokens.append(term)
                else:
                    tokens.extend(term[index : index + 2] for index in range(len(term) - 1))
            vector = [0.0] * self.dimensions
            for token in tokens or [text]:
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                bucket = int.from_bytes(digest, "big") % self.dimensions
                vector[bucket] += 1.0 if digest[0] & 1 else -1.0
            if not any(vector):
                vector[0] = 1.0
            vectors.append(vector)
        return vectors
