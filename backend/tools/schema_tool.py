from typing import Any
from uuid import UUID

from sqlalchemy import inspect
from sqlalchemy.exc import SQLAlchemyError

from backend.services.csv_service import (
    DATASET_METADATA_TABLE_NAME,
    DatasetNotFoundError,
    DatasetStorageError,
)
from backend.tools.database_access import open_readonly_dataset_engine


def get_database_schema(dataset_id: str) -> dict[str, Any]:
    """Return tables, columns, primary keys, foreign keys, and relationships for a dataset."""
    try:
        canonical_id = str(UUID(dataset_id))
        engine = open_readonly_dataset_engine(canonical_id)
    except (ValueError, TypeError, AttributeError) as error:
        raise DatasetNotFoundError("Dataset not found.") from error

    try:
        inspector = inspect(engine)
        table_names = [
            name
            for name in inspector.get_table_names()
            if name != DATASET_METADATA_TABLE_NAME
        ]
        tables: list[dict[str, Any]] = []
        relationships: list[dict[str, Any]] = []

        for table_name in table_names:
            column_records = inspector.get_columns(table_name)
            primary_key_columns = (
                inspector.get_pk_constraint(table_name).get("constrained_columns") or []
            )
            foreign_keys = inspector.get_foreign_keys(table_name)

            columns = [
                {
                    "name": column["name"],
                    "type": str(column["type"]),
                    "nullable": column["nullable"],
                    "primary_key": column["name"] in primary_key_columns,
                }
                for column in column_records
            ]
            table_foreign_keys: list[dict[str, Any]] = []
            for foreign_key in foreign_keys:
                reference = {
                    "name": foreign_key.get("name"),
                    "constrained_columns": foreign_key.get("constrained_columns") or [],
                    "referred_table": foreign_key.get("referred_table"),
                    "referred_columns": foreign_key.get("referred_columns") or [],
                }
                table_foreign_keys.append(reference)
                relationships.append(
                    {
                        "from_table": table_name,
                        "from_columns": reference["constrained_columns"],
                        "to_table": reference["referred_table"],
                        "to_columns": reference["referred_columns"],
                        "name": reference["name"],
                    }
                )

            tables.append(
                {
                    "name": table_name,
                    "columns": columns,
                    "primary_keys": primary_key_columns,
                    "foreign_keys": table_foreign_keys,
                }
            )
    except SQLAlchemyError as error:
        raise DatasetStorageError("The dataset schema could not be read.") from error
    finally:
        engine.dispose()

    return {
        "success": True,
        "dataset_id": canonical_id,
        "tables": tables,
        "relationships": relationships,
        "error": None,
    }


try:
    from typing import Annotated

    from langchain_core.tools import tool
    from langgraph.prebuilt import InjectedState
except ImportError as error:
    raise ImportError(
        "LangChain and LangGraph are required to expose the schema tool."
    ) from error


@tool("get_database_schema")
def get_database_schema_tool(
    dataset_id: Annotated[str, InjectedState("dataset_id")],
) -> dict[str, Any]:
    """Inspect the active uploaded dataset before writing SQL or when its schema is unclear.

    The dataset ID is injected from trusted LangGraph state and is not supplied by the model.
    Returns the available tables, their columns and types, primary/foreign keys, and relationships.
    """
    try:
        return get_database_schema(dataset_id)
    except DatasetNotFoundError:
        return {
            "success": False,
            "tables": [],
            "relationships": [],
            "error": "Dataset not found.",
        }
    except DatasetStorageError:
        return {
            "success": False,
            "tables": [],
            "relationships": [],
            "error": "Dataset schema could not be loaded.",
        }
