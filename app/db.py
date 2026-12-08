import json

from sqlalchemy import MetaData, cast
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.types import UserDefinedType


class Base(DeclarativeBase):
    # 所有 ORM 表共享的基类。统一约束命名规则方便查询数据库错误和管理迁移。
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_name)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )


class Vector(UserDefinedType):
    """Bind finite vectors as pgvector's text format with an explicit SQL cast."""

    cache_ok = True

    def get_col_spec(self, **kwargs):
        # 告诉 SQLAlchemy 在 PostgreSQL 中使用 pgvector 的 vector 类型。
        return "vector"

    def bind_expression(self, bindvalue):
        # 给 SQL 参数加显式 CAST，使数据库把序列化的文本当作向量解释。
        return cast(bindvalue, self)

    def bind_processor(self, dialect):
        # 将 Python 列表转成 pgvector 可读取的文本表示，同时拒绝非有限数。
        def encode(value):
            return (
                None if value is None else json.dumps(value, separators=(",", ":"), allow_nan=False)
            )

        return encode

    def result_processor(self, dialect, coltype):
        # 驱动按字符串返回向量时，转换为 Python 列表。
        def decode(value):
            return json.loads(value) if isinstance(value, str) else value

        return decode
