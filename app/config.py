from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_DATABASE_URL = "postgresql+psycopg://knowpilot:knowpilot@127.0.0.1:55432/knowpilot"
DEFAULT_TEST_DATABASE_URL = f"{DEFAULT_DATABASE_URL}_test"
WebSearchProviderName = Literal["disabled", "tavily", "baidu"]


class Settings(BaseSettings):
    # 优先读取环境变量和项目目录的 .env。KNOWPILOT_ 是配置前缀，聊天与向量服务可独立切换。
    model_config = SettingsConfigDict(
        env_prefix="KNOWPILOT_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    database_url: str = Field(default=DEFAULT_DATABASE_URL, repr=False)
    test_database_url: str = Field(default=DEFAULT_TEST_DATABASE_URL, repr=False)

    chat_provider: Literal["mock", "openai"] = "mock"
    chat_base_url: str = "https://api.openai.com/v1"
    chat_api_key: SecretStr | None = None
    chat_model: str | None = None
    chat_timeout_seconds: float = Field(default=30.0, gt=0, le=180)

    embedding_provider: Literal["mock", "openai"] = "mock"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: SecretStr | None = None
    embedding_model: str | None = None
    embedding_dimensions: int | None = Field(default=None, ge=1, le=16000)
    embedding_timeout_seconds: float = Field(default=30.0, gt=0, le=180)
    min_similarity: float = Field(default=0.25, ge=-1, le=1)

    web_search_provider: WebSearchProviderName = "disabled"
    web_search_api_key: SecretStr | None = None
    web_search_limit: int = Field(default=5, ge=1, le=10)
    web_search_timeout_seconds: float = Field(default=12, ge=1, le=45)

    agent_max_rounds: int = Field(default=5, ge=1, le=12)
    agent_max_tool_calls: int = Field(default=12, ge=1, le=32)
    agent_lease_seconds: float = Field(default=120, ge=30, le=600)
    agent_evidence_similarity: float = Field(default=0.5, ge=-1, le=1)
    history_turns: int = Field(default=6, ge=0, le=20)
    time_zone: str = "Asia/Shanghai"

    @field_validator("time_zone")
    @classmethod
    def validate_time_zone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ValueError, ZoneInfoNotFoundError):
            raise ValueError("Use an IANA time zone such as Asia/Shanghai") from None
        return value
