from sqlalchemy import URL, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.pool import NullPool

from backend.config import settings
from backend.services.csv_service import resolve_dataset_database


def open_readonly_dataset_engine(dataset_id: str) -> Engine:
    database_path = resolve_dataset_database(dataset_id)
    database_url = URL.create(
        "sqlite",
        database=f"file:{database_path.as_posix()}",
        query={"mode": "ro", "uri": "true"},
    )
    return create_engine(
        database_url,
        connect_args={"timeout": settings.sql_query_timeout_seconds},
        poolclass=NullPool,
    )
