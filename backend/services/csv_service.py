import csv
import io
import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_float_dtype,
    is_integer_dtype,
)
from sqlalchemy import (
    Boolean,
    Column,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    URL,
    create_engine,
    inspect,
    select,
)
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.sql.type_api import TypeEngine

logger = logging.getLogger(__name__)
UPLOADS_DIR = Path(__file__).resolve().parents[1] / "uploads"
DATASET_METADATA_TABLE_NAME = "__dataset_metadata__"
_TYPE_MAP: dict[str, type[TypeEngine[Any]]] = {
    "BOOLEAN": Boolean,
    "INTEGER": Integer,
    "REAL": Float,
    "TEXT": Text,
}


class CsvValidationError(ValueError):
    """Raised when an uploaded file is not a valid CSV dataset."""


class UnsupportedFileTypeError(CsvValidationError):
    """Raised when the upload does not have a CSV filename extension."""


class UploadLimitExceededError(CsvValidationError):
    """Raised when the configured upload or row limit is exceeded."""


class DatasetNotFoundError(LookupError):
    """Raised when a dataset identifier does not map to a stored dataset."""


class DatasetStorageError(RuntimeError):
    """Raised when a dataset database cannot be stored or read."""


@dataclass(frozen=True)
class DatasetDatabase:
    path: Path
    engine: Engine
    data_table: Table
    metadata_table: Table


def validate_csv(
    content: bytes,
    filename: str | None,
    max_upload_size_bytes: int,
    max_rows: int,
) -> list[str]:
    if not filename or Path(filename.replace("\\", "/")).suffix.lower() != ".csv":
        raise UnsupportedFileTypeError("Only files with a .csv extension are accepted.")
    if len(content) > max_upload_size_bytes:
        raise UploadLimitExceededError(
            f"The uploaded file exceeds the {max_upload_size_bytes}-byte limit."
        )
    if not content:
        raise CsvValidationError("The uploaded CSV file is empty.")

    try:
        text = content.decode("utf-8-sig")
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        headers = next(reader, None)
        if not headers or all(not header.strip() for header in headers):
            raise CsvValidationError("The CSV file must contain a header row.")
        if any(not header.strip() for header in headers):
            raise CsvValidationError("CSV column names must not be blank.")
        if any("\x00" in header for header in headers):
            raise CsvValidationError("CSV column names cannot contain null characters.")

        normalized_headers = [header.strip().casefold() for header in headers]
        if len(normalized_headers) != len(set(normalized_headers)):
            raise CsvValidationError("Duplicate CSV column names are not allowed.")

        row_count = 0
        for row in reader:
            if not row:
                continue
            row_count += 1
            if row_count > max_rows:
                raise UploadLimitExceededError(
                    f"The CSV file exceeds the {max_rows}-row limit."
                )
    except UnicodeDecodeError as error:
        raise CsvValidationError("CSV files must use UTF-8 encoding.") from error
    except csv.Error as error:
        raise CsvValidationError("The uploaded file contains malformed CSV data.") from error

    return headers


def load_csv(content: bytes) -> pd.DataFrame:
    try:
        dataframe = pd.read_csv(
            io.BytesIO(content),
            encoding="utf-8-sig",
            on_bad_lines="error",
            dtype_backend="numpy_nullable",
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise CsvValidationError("The uploaded file contains invalid CSV data.") from error
    if len(dataframe.columns) == 0:
        raise CsvValidationError("The CSV file must contain a header row.")
    return dataframe


def infer_column_types(dataframe: pd.DataFrame) -> dict[str, str]:
    inferred_types: dict[str, str] = {}
    for column_name in dataframe.columns:
        column = dataframe[column_name]
        if is_bool_dtype(column.dtype):
            sql_type = "BOOLEAN"
        elif is_integer_dtype(column.dtype):
            sql_type = "INTEGER"
        elif is_float_dtype(column.dtype):
            sql_type = "REAL"
        else:
            sql_type = "TEXT"
        inferred_types[str(column_name)] = sql_type
    return inferred_types


def sanitize_table_name(filename: str) -> str:
    basename = filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1]
    stem = basename.rsplit(".", maxsplit=1)[0] if "." in basename else basename
    ascii_stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode()
    table_name = re.sub(r"[^A-Za-z0-9_]+", "_", ascii_stem).strip("_").lower()
    if not table_name:
        table_name = "dataset"
    if table_name[0].isdigit():
        table_name = f"dataset_{table_name}"
    return table_name[:100]


def create_dataset_database(
    dataset_id: str,
    table_name: str,
    inferred_column_types: dict[str, str],
    uploads_dir: Path = UPLOADS_DIR,
) -> DatasetDatabase:
    canonical_id = _canonical_dataset_id(dataset_id)
    database_path = uploads_dir / f"{canonical_id}.sqlite3"
    if database_path.exists():
        raise DatasetStorageError("A database already exists for this dataset ID.")

    engine: Engine | None = None
    try:
        uploads_dir.mkdir(parents=True, exist_ok=True)
        engine = create_engine(URL.create("sqlite", database=str(database_path)))
        metadata = MetaData()
        data_columns = [
            Column(
                name,
                _TYPE_MAP[sql_type](),
                nullable=True,
                quote=True,
            )
            for name, sql_type in inferred_column_types.items()
        ]
        if not data_columns:
            raise CsvValidationError("The CSV file must contain at least one column.")
        data_table = Table(table_name, metadata, *data_columns, quote=True)
        metadata_table = _define_metadata_table(metadata)
        metadata.create_all(engine)
        return DatasetDatabase(
            path=database_path,
            engine=engine,
            data_table=data_table,
            metadata_table=metadata_table,
        )
    except Exception:
        if engine is not None:
            engine.dispose()
        _remove_database_files(database_path)
        raise


def insert_csv_data(
    connection: Connection,
    table: Table,
    dataframe: pd.DataFrame,
) -> int:
    records: list[dict[str, Any]] = []
    for row in dataframe.to_dict(orient="records"):
        record: dict[str, Any] = {}
        for column_name, value in row.items():
            if value is None or pd.isna(value):
                record[column_name] = None
            elif isinstance(value, np.generic):
                record[column_name] = value.item()
            else:
                record[column_name] = value
        records.append(record)

    if records:
        connection.execute(table.insert(), records)
    return len(records)


def get_dataset_schema(
    dataset_id: str,
    uploads_dir: Path = UPLOADS_DIR,
) -> dict[str, Any]:
    metadata = _load_dataset_metadata(dataset_id, uploads_dir)
    database_path = _database_path(dataset_id, uploads_dir)
    engine = _create_read_engine(database_path)
    try:
        schema_columns = inspect(engine).get_columns(metadata["table_name"])
    except SQLAlchemyError as error:
        raise DatasetStorageError("The dataset schema could not be read.") from error
    finally:
        engine.dispose()

    return {
        **_public_metadata(metadata),
        "columns": [
            {
                "name": column["name"],
                "type": str(column["type"]),
                "nullable": column["nullable"],
            }
            for column in schema_columns
        ],
    }


def resolve_dataset_database(
    dataset_id: str,
    uploads_dir: Path | None = None,
) -> Path:
    registry_dir = uploads_dir if uploads_dir is not None else UPLOADS_DIR
    _load_dataset_metadata(dataset_id, registry_dir)
    return _database_path(dataset_id, registry_dir)


def list_datasets(uploads_dir: Path = UPLOADS_DIR) -> list[dict[str, Any]]:
    if not uploads_dir.exists():
        return []

    datasets: list[dict[str, Any]] = []
    for database_path in sorted(uploads_dir.glob("*.sqlite3")):
        try:
            canonical_id = str(UUID(database_path.stem))
        except ValueError:
            continue
        metadata = _read_dataset_metadata(database_path, canonical_id)
        if metadata is not None:
            datasets.append(_public_metadata(metadata))
    return datasets


def process_uploaded_csv(
    content: bytes,
    filename: str | None,
    max_upload_size_bytes: int,
    max_csv_rows: int,
    uploads_dir: Path = UPLOADS_DIR,
) -> dict[str, Any]:
    headers = validate_csv(
        content,
        filename,
        max_upload_size_bytes=max_upload_size_bytes,
        max_rows=max_csv_rows,
    )
    dataframe = load_csv(content)
    if len(dataframe) > max_csv_rows:
        raise UploadLimitExceededError(
            f"The CSV file exceeds the {max_csv_rows}-row limit."
        )
    if list(dataframe.columns) != headers:
        raise CsvValidationError("CSV headers could not be read consistently.")

    dataset_id = str(uuid4())
    table_name = sanitize_table_name(filename or "dataset.csv")
    inferred_types = infer_column_types(dataframe)
    dataset: DatasetDatabase | None = None
    database_path = uploads_dir / f"{dataset_id}.sqlite3"
    try:
        dataset = create_dataset_database(
            dataset_id=dataset_id,
            table_name=table_name,
            inferred_column_types=inferred_types,
            uploads_dir=uploads_dir,
        )
        with dataset.engine.begin() as connection:
            row_count = insert_csv_data(connection, dataset.data_table, dataframe)
            connection.execute(
                dataset.metadata_table.insert().values(
                    dataset_id=dataset_id,
                    original_filename=filename,
                    table_name=table_name,
                    row_count=row_count,
                    column_names_json=json.dumps(headers),
                    inferred_column_types_json=json.dumps(inferred_types),
                    created_at=datetime.now(timezone.utc).isoformat(),
                )
            )
    except SQLAlchemyError as error:
        if dataset is not None:
            dataset.engine.dispose()
        _remove_database_files(database_path)
        raise DatasetStorageError("The dataset database could not be created.") from error
    except Exception:
        if dataset is not None:
            dataset.engine.dispose()
        _remove_database_files(database_path)
        raise
    finally:
        if dataset is not None:
            dataset.engine.dispose()

    return {
        "dataset_id": dataset_id,
        "original_filename": filename,
        "table_name": table_name,
        "row_count": row_count,
        "column_names": headers,
        "inferred_column_types": inferred_types,
        "database_status": "created",
    }


def _define_metadata_table(metadata: MetaData) -> Table:
    return Table(
        DATASET_METADATA_TABLE_NAME,
        metadata,
        Column("dataset_id", String(36), primary_key=True),
        Column("original_filename", Text, nullable=False),
        Column("table_name", String(100), nullable=False),
        Column("row_count", Integer, nullable=False),
        Column("column_names_json", Text, nullable=False),
        Column("inferred_column_types_json", Text, nullable=False),
        Column("created_at", String(40), nullable=False),
        quote=True,
    )


def _canonical_dataset_id(dataset_id: str) -> str:
    try:
        return str(UUID(dataset_id))
    except (ValueError, TypeError, AttributeError) as error:
        raise DatasetNotFoundError("Dataset not found.") from error


def _database_path(dataset_id: str, uploads_dir: Path) -> Path:
    canonical_id = _canonical_dataset_id(dataset_id)
    path = uploads_dir / f"{canonical_id}.sqlite3"
    if not path.is_file():
        raise DatasetNotFoundError("Dataset not found.")
    return path


def _create_read_engine(database_path: Path) -> Engine:
    try:
        return create_engine(URL.create("sqlite", database=str(database_path)))
    except SQLAlchemyError as error:
        raise DatasetStorageError("The dataset database could not be opened.") from error


def _load_dataset_metadata(dataset_id: str, uploads_dir: Path) -> dict[str, Any]:
    canonical_id = _canonical_dataset_id(dataset_id)
    database_path = _database_path(canonical_id, uploads_dir)
    metadata = _read_dataset_metadata(database_path, canonical_id)
    if metadata is None:
        raise DatasetNotFoundError("Dataset not found.")
    return metadata


def _read_dataset_metadata(
    database_path: Path,
    dataset_id: str,
) -> dict[str, Any] | None:
    engine = _create_read_engine(database_path)
    metadata_table = _define_metadata_table(MetaData())
    try:
        if not inspect(engine).has_table(DATASET_METADATA_TABLE_NAME):
            return None
        with engine.connect() as connection:
            row = connection.execute(
                select(metadata_table).where(metadata_table.c.dataset_id == dataset_id)
            ).mappings().one_or_none()
    except SQLAlchemyError as error:
        raise DatasetStorageError("Dataset metadata could not be read.") from error
    finally:
        engine.dispose()

    if row is None:
        return None
    return {
        "dataset_id": row["dataset_id"],
        "original_filename": row["original_filename"],
        "table_name": row["table_name"],
        "row_count": row["row_count"],
        "column_names": json.loads(row["column_names_json"]),
        "inferred_column_types": json.loads(row["inferred_column_types_json"]),
        "created_at": row["created_at"],
    }


def _public_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset_id": metadata["dataset_id"],
        "original_filename": metadata["original_filename"],
        "table_name": metadata["table_name"],
        "row_count": metadata["row_count"],
        "column_names": metadata["column_names"],
        "inferred_column_types": metadata["inferred_column_types"],
        "database_status": "ready",
        "created_at": metadata["created_at"],
    }


def _remove_database_files(database_path: Path) -> None:
    for path in (
        database_path,
        Path(f"{database_path}-journal"),
        Path(f"{database_path}-wal"),
        Path(f"{database_path}-shm"),
    ):
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            logger.exception("Could not remove incomplete dataset database")
            raise DatasetStorageError(
                "An incomplete dataset database could not be cleaned up."
            ) from error
