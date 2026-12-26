import os
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine
from sqlalchemy.pool import StaticPool


def database_url() -> str:
    return os.getenv("DATABASE_URL", "sqlite:///./es_service.sqlite")


def connect(url: str) -> Engine:
    if url in ("sqlite://", "sqlite:///:memory:"):
        return create_engine(
            url, connect_args={"check_same_thread": False}, poolclass=StaticPool
        )
    return create_engine(url, pool_pre_ping=True)


def migrate(engine: Engine) -> None:
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).parent / "migrations"))
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            # Serialize schema upgrades across workers starting together.
            connection.exec_driver_sql("SELECT pg_advisory_xact_lock(72621001)")
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
