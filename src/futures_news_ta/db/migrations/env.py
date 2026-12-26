from alembic import context
from sqlalchemy import Connection

from futures_news_ta.db.database import connect, database_url
from futures_news_ta.db.tables import Base


def apply(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()


existing = context.config.attributes.get("connection")
if existing is not None:
    apply(existing)
else:
    with connect(database_url()).begin() as connection:
        apply(connection)
