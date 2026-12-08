from sqlalchemy import create_engine, pool

from alembic import context
from app.config import Settings
from app.models import Base


def run_migrations(connection) -> None:
    # 将连接和 ORM 元数据交给 Alembic，在迁移事务中逐个执行版本脚本。
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()


# 离线模式只生成 SQL，在线模式使用传入的连接或新建连接实际执行迁移。
if context.is_offline_mode():
    context.configure(
        url=Settings().database_url,
        target_metadata=Base.metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()
elif existing_connection := context.config.attributes.get("connection"):
    run_migrations(existing_connection)
else:
    engine = create_engine(
        Settings().database_url,
        poolclass=pool.NullPool,
        hide_parameters=True,
        connect_args={"connect_timeout": 5},
    )
    try:
        with engine.connect() as connection:
            run_migrations(connection)
    finally:
        engine.dispose()
