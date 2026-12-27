import base64
import math
import sqlite3
import time
from datetime import date, datetime
from typing import Annotated, Any

import sqlglot
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlglot import exp
from sqlglot.errors import ParseError

from backend.config import settings
from backend.services.csv_service import (
    DATASET_METADATA_TABLE_NAME,
    DatasetNotFoundError,
    DatasetStorageError,
)
from backend.tools.database_access import open_readonly_dataset_engine


_ALLOWED_QUERY_TYPES = (exp.Select, exp.Union, exp.Intersect, exp.Except)


def execute_sql(dataset_id: str, query: str) -> dict[str, Any]:
    """Execute one read-only SELECT query against the registered dataset."""
    if not isinstance(query, str) or not query.strip():
        return _failure("A SQL SELECT query is required.")

    try:
        statements = sqlglot.parse(query, read="sqlite")
    except ParseError:
        return _failure("The SQL query has invalid syntax.")

    if len(statements) != 1:
        return _failure("Only one SQL statement is allowed.")
    statement = statements[0]
    if not isinstance(statement, _ALLOWED_QUERY_TYPES):
        return _failure("Only read-only SELECT queries are allowed.")

    try:
        engine = open_readonly_dataset_engine(dataset_id)
    except DatasetNotFoundError:
        return _failure("Dataset not found or not available.")
    except DatasetStorageError:
        return _failure("The dataset database could not be opened.")
    except SQLAlchemyError:
        return _failure("The dataset database could not be opened.")

    timeout_state = {"exceeded": False}
    deadline = time.monotonic() + settings.sql_query_timeout_seconds
    try:
        with engine.connect() as connection:
            raw_connection = connection.connection.driver_connection
            raw_connection.set_authorizer(_sqlite_authorizer)

            def query_progress() -> int:
                if time.monotonic() >= deadline:
                    timeout_state["exceeded"] = True
                    return 1
                return 0

            raw_connection.set_progress_handler(query_progress, 1000)
            try:
                validated_query = statement.sql(dialect="sqlite")
                result = connection.execute(text(validated_query))
                result_columns = list(result.keys())
                fetched_rows = result.fetchmany(settings.sql_result_limit + 1)
            finally:
                raw_connection.set_progress_handler(None, 0)
                raw_connection.set_authorizer(None)

        truncated = len(fetched_rows) > settings.sql_result_limit
        fetched_rows = fetched_rows[: settings.sql_result_limit]
        columns = _unique_column_names(result_columns)
        rows = [
            {
                column_name: _json_safe(value)
                for column_name, value in zip(columns, row)
            }
            for row in fetched_rows
        ]
        return {
            "success": True,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "error": None,
        }
    except SQLAlchemyError as error:
        if timeout_state["exceeded"]:
            return _failure("The SQL query exceeded the execution time limit.")
        return _failure(_safe_database_error(error))
    finally:
        engine.dispose()


def _sqlite_authorizer(
    action: int,
    first_argument: str | None,
    second_argument: str | None,
    _database_name: str | None,
    _trigger_name: str | None,
) -> int:
    denied_actions = {
        sqlite3.SQLITE_ATTACH,
        sqlite3.SQLITE_DETACH,
        sqlite3.SQLITE_PRAGMA,
    }
    if _database_name is not None and _database_name != "main":
        return sqlite3.SQLITE_DENY
    if _trigger_name is not None and action in {
        sqlite3.SQLITE_INSERT,
        sqlite3.SQLITE_UPDATE,
        sqlite3.SQLITE_DELETE,
    }:
        return sqlite3.SQLITE_DENY
    if action in denied_actions:
        return sqlite3.SQLITE_DENY
    if (
        action == sqlite3.SQLITE_READ
        and (first_argument or "").casefold() == DATASET_METADATA_TABLE_NAME.casefold()
    ):
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION:
        function_name = (second_argument or first_argument or "").casefold()
        if function_name == "load_extension":
            return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _safe_database_error(error: SQLAlchemyError) -> str:
    database_message = str(getattr(error, "orig", error)).casefold()
    if "no such table" in database_message:
        return "The query references an unknown table."
    if "no such column" in database_message:
        return "The query references an unknown column."
    if "ambiguous column" in database_message:
        return "The query references an ambiguous column."
    if "no such function" in database_message:
        return "The query uses an unsupported SQL function."
    if "syntax error" in database_message or "incomplete input" in database_message:
        return "The SQL query has invalid syntax."
    if "not authorized" in database_message or "authorization denied" in database_message:
        return "The query attempted a restricted database operation."
    return "The SQL query could not be executed."


def _unique_column_names(column_names: list[str]) -> list[str]:
    used_names: set[str] = set()
    unique_names: list[str] = []
    for column_name in column_names:
        candidate = column_name
        occurrence = 2
        while candidate in used_names:
            candidate = f"{column_name}_{occurrence}"
            occurrence += 1
        used_names.add(candidate)
        unique_names.append(candidate)
    return unique_names


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _failure(message: str) -> dict[str, Any]:
    return {
        "success": False,
        "columns": [],
        "rows": [],
        "row_count": 0,
        "truncated": False,
        "error": message,
    }


@tool("execute_readonly_sql")
def execute_sql_tool(
    query: str,
    dataset_id: Annotated[str, InjectedState("dataset_id")],
) -> dict[str, Any]:
    """Run one read-only SELECT query against the active uploaded dataset.

    Use after inspecting the schema. The dataset ID is injected from trusted LangGraph state;
    provide only the SQL query. Writes, DDL, multiple statements, and access to other databases
    are not allowed. Results are limited to the configured maximum row count.
    """
    return execute_sql(dataset_id=dataset_id, query=query)
