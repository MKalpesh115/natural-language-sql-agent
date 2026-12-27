import hashlib
import os
from typing import Any

import requests
import streamlit as st

DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
BACKEND_BASE_URL = (
    os.getenv("BACKEND_BASE_URL", DEFAULT_BACKEND_URL).strip().rstrip("/")
    or DEFAULT_BACKEND_URL
)
SHORT_TIMEOUT = (4, 20)
UPLOAD_TIMEOUT = (4, 90)
CHAT_TIMEOUT = (5, 180)


class BackendAPIError(RuntimeError):
    """Raised when the FastAPI service cannot return a usable response."""


def request_json(
    method: str,
    path: str,
    *,
    timeout: tuple[float, float] = SHORT_TIMEOUT,
    accept_chat_error: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    try:
        response = requests.request(
            method,
            f"{BACKEND_BASE_URL}{path}",
            timeout=timeout,
            **kwargs,
        )
    except requests.Timeout as error:
        raise BackendAPIError(
            "The backend request timed out. Please try again."
        ) from error
    except requests.ConnectionError as error:
        raise BackendAPIError(
            "Cannot reach the FastAPI backend. Check that it is running."
        ) from error
    except requests.RequestException as error:
        raise BackendAPIError("The request to the backend failed.") from error

    try:
        payload = response.json()
    except ValueError as error:
        raise BackendAPIError(
            "The backend returned an invalid response."
        ) from error

    if not isinstance(payload, dict):
        raise BackendAPIError("The backend returned an unexpected response format.")

    if not response.ok:
        if accept_chat_error and _is_chat_response(payload):
            return payload
        raise BackendAPIError(_http_error_message(response.status_code, payload))
    return payload


def _http_error_message(status_code: int, payload: dict[str, Any]) -> str:
    detail = payload.get("detail")
    if status_code == 404:
        return "The selected dataset was not found. Refresh the dataset list."
    if status_code == 413:
        return "The CSV exceeds the backend upload size or row limit."
    if status_code == 415:
        return "Only CSV files are accepted."
    if status_code == 422:
        return "The backend rejected the request. Check the dataset and question."
    if status_code == 502:
        return "The language model provider could not complete the request."
    if status_code >= 500:
        return "The backend could not process the request."
    if isinstance(detail, str) and detail:
        return detail
    return f"The backend returned an error (HTTP {status_code})."


def _is_chat_response(payload: dict[str, Any]) -> bool:
    return (
        isinstance(payload.get("success"), bool)
        and isinstance(payload.get("dataset_id"), str)
        and isinstance(payload.get("question"), str)
        and isinstance(payload.get("answer"), str)
        and (
            payload.get("generated_sql") is None
            or isinstance(payload.get("generated_sql"), str)
        )
        and isinstance(payload.get("tool_calls"), list)
        and all(isinstance(tool_call, dict) for tool_call in payload["tool_calls"])
        and (payload.get("error") is None or isinstance(payload.get("error"), str))
    )


def _is_upload_response(payload: dict[str, Any]) -> bool:
    return (
        payload.get("success") is True
        and isinstance(payload.get("dataset_id"), str)
        and isinstance(payload.get("original_filename"), str)
        and isinstance(payload.get("table_name"), str)
        and isinstance(payload.get("row_count"), int)
        and isinstance(payload.get("columns"), list)
        and all(isinstance(column, str) for column in payload["columns"])
        and isinstance(payload.get("message"), str)
    )


def _is_dataset_list(payload: dict[str, Any]) -> bool:
    datasets = payload.get("datasets")
    if not isinstance(datasets, list):
        return False
    return all(
        isinstance(dataset, dict)
        and isinstance(dataset.get("dataset_id"), str)
        and isinstance(dataset.get("original_filename"), str)
        and isinstance(dataset.get("table_name"), str)
        and isinstance(dataset.get("row_count"), int)
        for dataset in datasets
    )


def _is_schema_response(payload: dict[str, Any]) -> bool:
    tables = payload.get("tables")
    return (
        isinstance(payload.get("success"), bool)
        and isinstance(payload.get("dataset_id"), str)
        and isinstance(tables, list)
        and all(
            isinstance(table, dict)
            and isinstance(table.get("name"), str)
            and isinstance(table.get("columns"), list)
            for table in tables
        )
    )


def _format_dataset(dataset_id: str, datasets_by_id: dict[str, dict[str, Any]]) -> str:
    dataset = datasets_by_id[dataset_id]
    return (
        f"{dataset['original_filename']} · {dataset['row_count']:,} rows "
        f"· {dataset['table_name']}"
    )


def _render_schema(schema: dict[str, Any] | None, error: str | None) -> None:
    with st.sidebar.expander("Database schema", expanded=False):
        if error:
            st.error(error)
            return
        if not schema:
            st.info("Select a dataset to inspect its schema.")
            return
        if not schema.get("success"):
            st.error(schema.get("error") or "Schema could not be loaded.")
            return

        tables = schema.get("tables", [])
        if not tables:
            st.info("This dataset has no tables.")
        for table in tables:
            st.markdown(f"**{table['name']}**")
            columns = table.get("columns", [])
            if columns:
                st.dataframe(
                    [
                        {
                            "Column": column["name"],
                            "Type": column["type"],
                            "Nullable": column["nullable"],
                            "Primary key": column["primary_key"],
                        }
                        for column in columns
                    ],
                    hide_index=True,
                    width="stretch",
                )
            foreign_keys = table.get("foreign_keys", [])
            for foreign_key in foreign_keys:
                local_columns = ", ".join(foreign_key["constrained_columns"])
                referenced_columns = ", ".join(foreign_key["referred_columns"])
                st.caption(
                    f"Relationship: {local_columns} → "
                    f"{foreign_key['referred_table']}.{referenced_columns}"
                )


def _render_assistant_message(message: dict[str, Any]) -> None:
    answer = message.get("answer")
    if answer:
        st.markdown(answer)
    if message.get("error"):
        st.error(message["error"])

    generated_sql = message.get("generated_sql")
    if generated_sql:
        with st.expander("Generated SQL"):
            st.code(generated_sql, language="sql")

    tool_calls = message.get("tool_calls") or []
    if tool_calls:
        with st.expander("Tool execution details"):
            for index, tool_call in enumerate(tool_calls, start=1):
                st.markdown(
                    f"**{index}. {tool_call.get('tool_name', 'Tool')}**"
                )
                query = tool_call.get("query")
                if query:
                    st.code(query, language="sql")
                result = tool_call.get("result")
                if isinstance(result, dict):
                    if result.get("error"):
                        st.warning(result["error"])
                    st.json(result)
                elif result is not None:
                    st.write(result)


def main() -> None:
    st.set_page_config(
        page_title="Natural Language SQL Agent",
        page_icon="📊",
        layout="wide",
    )
    st.title("Natural Language SQL Agent")
    st.caption("Ask questions about your data using natural language.")

    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("active_dataset_id", None)
    st.session_state.setdefault("dataset_schema", None)
    st.session_state.setdefault("schema_dataset_id", None)
    st.session_state.setdefault("schema_error", None)
    st.session_state.setdefault("last_upload", None)
    st.session_state.setdefault("last_upload_digest", None)

    with st.sidebar:
        st.header("Your data")
        uploaded_file = st.file_uploader(
            "Upload a CSV file",
            type=["csv"],
            accept_multiple_files=False,
            help="The backend validates the file and creates an isolated dataset.",
        )
        upload_bytes = uploaded_file.getvalue() if uploaded_file else None
        upload_digest = (
            hashlib.sha256(upload_bytes).hexdigest() if upload_bytes is not None else None
        )
        already_uploaded = (
            upload_digest is not None
            and upload_digest == st.session_state.last_upload_digest
        )
        if st.button(
            "Upload CSV",
            type="primary",
            disabled=uploaded_file is None or already_uploaded,
            width="stretch",
        ):
            try:
                with st.spinner("Uploading and preparing your dataset..."):
                    upload_result = request_json(
                        "POST",
                        "/upload-csv",
                        timeout=UPLOAD_TIMEOUT,
                        files={
                            "file": (
                                uploaded_file.name,
                                upload_bytes,
                                uploaded_file.type or "text/csv",
                            )
                        },
                    )
                    if not _is_upload_response(upload_result):
                        raise BackendAPIError(
                            "The backend returned an invalid CSV upload response."
                        )
                st.session_state.last_upload = upload_result
                st.session_state.last_upload_digest = upload_digest
                st.session_state.dataset_selector = upload_result["dataset_id"]
                st.rerun()
            except BackendAPIError as error:
                st.error(str(error))

        last_upload = st.session_state.last_upload
        if last_upload:
            st.success(last_upload.get("message", "CSV uploaded successfully."))
            st.caption(
                f"{last_upload['original_filename']} · "
                f"{last_upload['row_count']:,} rows · "
                f"Table: {last_upload['table_name']}"
            )
            st.write("Columns: " + ", ".join(last_upload.get("columns", [])))

        st.divider()
        try:
            health = request_json("GET", "/health", timeout=SHORT_TIMEOUT)
            if health.get("status") == "healthy":
                st.success("Backend connected")
            else:
                st.warning("Backend health check returned an unexpected status.")
        except BackendAPIError as error:
            st.error(str(error))
            health = None

        datasets: list[dict[str, Any]] = []
        datasets_loaded = False
        if health is not None:
            try:
                dataset_response = request_json(
                    "GET", "/datasets", timeout=SHORT_TIMEOUT
                )
                if not _is_dataset_list(dataset_response):
                    raise BackendAPIError(
                        "The backend returned an invalid dataset list."
                    )
                datasets = dataset_response["datasets"]
                datasets_loaded = True
            except BackendAPIError as error:
                st.error(str(error))

        if datasets_loaded:
            datasets_by_id = {
                dataset["dataset_id"]: dataset
                for dataset in datasets
                if isinstance(dataset, dict) and isinstance(dataset.get("dataset_id"), str)
            }
            dataset_ids = list(datasets_by_id)
            if dataset_ids:
                current_selection = st.session_state.get("dataset_selector")
                if current_selection not in datasets_by_id:
                    current_selection = st.session_state.active_dataset_id
                if current_selection not in datasets_by_id:
                    current_selection = dataset_ids[0]
                if st.session_state.get("dataset_selector") != current_selection:
                    st.session_state.dataset_selector = current_selection

                selected_dataset_id = st.selectbox(
                    "Select a dataset",
                    options=dataset_ids,
                    format_func=lambda value: _format_dataset(value, datasets_by_id),
                    key="dataset_selector",
                )
                if selected_dataset_id != st.session_state.active_dataset_id:
                    st.session_state.active_dataset_id = selected_dataset_id
                    st.session_state.chat_history = []
                    st.session_state.dataset_schema = None
                    st.session_state.schema_dataset_id = None
                    st.session_state.schema_error = None
            else:
                st.info("Upload a CSV to get started.")
                if st.session_state.active_dataset_id is not None:
                    st.session_state.active_dataset_id = None
                    st.session_state.dataset_selector = None
                    st.session_state.chat_history = []
                    st.session_state.dataset_schema = None
                    st.session_state.schema_dataset_id = None
                    st.session_state.schema_error = None
        else:
            datasets_by_id = {}
            dataset_ids = []

        selected_dataset_id = st.session_state.active_dataset_id
        if selected_dataset_id and datasets_loaded:
            if st.session_state.schema_dataset_id != selected_dataset_id:
                try:
                    schema = request_json(
                        "GET",
                        f"/datasets/{selected_dataset_id}/schema",
                        timeout=SHORT_TIMEOUT,
                    )
                    if not _is_schema_response(schema):
                        raise BackendAPIError(
                            "The backend returned an invalid schema response."
                        )
                    st.session_state.dataset_schema = schema
                    st.session_state.schema_error = None
                except BackendAPIError as error:
                    st.session_state.dataset_schema = None
                    st.session_state.schema_error = str(error)
                st.session_state.schema_dataset_id = selected_dataset_id
        _render_schema(
            st.session_state.dataset_schema,
            st.session_state.schema_error,
        )

        if st.button(
            "Clear conversation",
            disabled=not st.session_state.chat_history,
            width="stretch",
        ):
            st.session_state.chat_history = []
            st.rerun()

    active_dataset_id = st.session_state.active_dataset_id
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                _render_assistant_message(message)

    if not active_dataset_id:
        st.info("Upload or select a dataset in the sidebar to start a conversation.")

    question = st.chat_input(
        "Ask a question about your selected dataset...",
        disabled=not active_dataset_id,
        max_chars=10_000,
    )
    if question is None:
        return
    question = question.strip()
    if not question:
        st.warning("Enter a question before sending.")
        return
    if not active_dataset_id:
        st.warning("Select a dataset before asking a question.")
        return

    st.session_state.chat_history.append(
        {"role": "user", "content": question}
    )
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Analyzing your question..."):
                agent_response = request_json(
                    "POST",
                    "/chat",
                    timeout=CHAT_TIMEOUT,
                    accept_chat_error=True,
                    json={
                        "dataset_id": active_dataset_id,
                        "question": question,
                    },
                )
            if not _is_chat_response(agent_response):
                raise BackendAPIError(
                    "The backend returned an incomplete chat response."
                )
            assistant_message = {
                "role": "assistant",
                "answer": agent_response["answer"],
                "generated_sql": agent_response["generated_sql"],
                "tool_calls": agent_response["tool_calls"],
                "error": agent_response["error"],
            }
            _render_assistant_message(assistant_message)
        except BackendAPIError as error:
            assistant_message = {
                "role": "assistant",
                "answer": "",
                "generated_sql": None,
                "tool_calls": [],
                "error": str(error),
            }
            st.error(str(error))
    st.session_state.chat_history.append(assistant_message)


if __name__ == "__main__":
    main()
