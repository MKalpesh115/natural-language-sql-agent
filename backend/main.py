import logging

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from sqlalchemy.exc import SQLAlchemyError

from backend.agent.graph import run_sql_agent
from backend.api_models import (
    ChatRequest,
    ChatResponse,
    CsvUploadResponse,
    DatabaseSchemaResponse,
    DatasetListResponse,
    HealthResponse,
)
from backend.config import settings
from backend.services.csv_service import (
    CsvValidationError,
    DatasetNotFoundError,
    DatasetStorageError,
    UploadLimitExceededError,
    UnsupportedFileTypeError,
    list_datasets,
    process_uploaded_csv,
)
from backend.tools.schema_tool import get_database_schema

app = FastAPI(title="Natural Language SQL Agent")
logger = logging.getLogger(__name__)


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Check API health",
    description="Return the service health status.",
)
def health() -> HealthResponse:
    return HealthResponse(status="healthy", service="Natural Language SQL Agent")


@app.post(
    "/upload-csv",
    status_code=201,
    response_model=CsvUploadResponse,
    summary="Upload a CSV dataset",
    description="Validate a CSV and create an isolated SQLite database for it.",
    responses={400: {"description": "Invalid CSV"}, 413: {"description": "Upload limit exceeded"}},
)
async def upload_csv(
    file: UploadFile = File(..., description="CSV file to upload"),
) -> CsvUploadResponse:
    try:
        content = await file.read(settings.max_upload_size_bytes + 1)
        result = process_uploaded_csv(
            content=content,
            filename=file.filename,
            max_upload_size_bytes=settings.max_upload_size_bytes,
            max_csv_rows=settings.max_csv_rows,
        )
        return CsvUploadResponse(
            success=True,
            dataset_id=result["dataset_id"],
            original_filename=result["original_filename"],
            table_name=result["table_name"],
            row_count=result["row_count"],
            columns=result["column_names"],
            message="CSV uploaded and database created successfully.",
        )
    except UnsupportedFileTypeError as error:
        raise HTTPException(status_code=415, detail=str(error)) from error
    except UploadLimitExceededError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except CsvValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except DatasetStorageError as error:
        logger.exception("Could not store uploaded CSV dataset")
        raise HTTPException(
            status_code=500, detail="The dataset could not be stored."
        ) from error
    except SQLAlchemyError as error:
        logger.exception("Database error while storing uploaded CSV dataset")
        raise HTTPException(
            status_code=500, detail="The dataset could not be stored."
        ) from error
    finally:
        await file.close()


@app.get(
    "/datasets",
    response_model=DatasetListResponse,
    summary="List uploaded datasets",
    description="Return dataset metadata without server filesystem paths.",
)
def get_datasets() -> DatasetListResponse:
    try:
        return DatasetListResponse(datasets=list_datasets())
    except (DatasetStorageError, SQLAlchemyError, ValueError) as error:
        logger.exception("Could not list uploaded CSV datasets")
        raise HTTPException(
            status_code=500, detail="Datasets could not be loaded."
        ) from error


@app.get(
    "/datasets/{dataset_id}/schema",
    response_model=DatabaseSchemaResponse,
    summary="Inspect a dataset schema",
    description="List the selected dataset's tables, columns, keys, and relationships.",
)
def get_schema(dataset_id: str) -> DatabaseSchemaResponse:
    try:
        return DatabaseSchemaResponse.model_validate(get_database_schema(dataset_id))
    except DatasetNotFoundError as error:
        raise HTTPException(status_code=404, detail="Dataset not found.") from error
    except (DatasetStorageError, SQLAlchemyError) as error:
        logger.exception("Could not load dataset schema")
        raise HTTPException(
            status_code=500, detail="Dataset schema could not be loaded."
        ) from error


@app.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask a question about a dataset",
    description=(
        "Pass a trusted dataset ID and a natural-language question to the LangGraph SQL agent."
    ),
    responses={
        404: {"description": "Dataset not found"},
        422: {"description": "Invalid request"},
        502: {"description": "Language model provider failure"},
        500: {"description": "Agent execution failure"},
    },
)
def chat(request: ChatRequest, response: Response) -> ChatResponse:
    try:
        result = run_sql_agent(
            question=request.question,
            dataset_id=request.dataset_id,
        )
    except Exception as error:
        logger.error("SQL agent invocation failed (%s)", type(error).__name__)
        response.status_code = 500
        return ChatResponse(
            success=False,
            dataset_id=request.dataset_id,
            question=request.question,
            answer="",
            generated_sql=None,
            tool_calls=[],
            error="The SQL agent failed to execute.",
        )

    error_message = result.get("error")
    if error_message == "Dataset not found or not available.":
        response.status_code = 404
    elif error_message == "The language model request failed.":
        response.status_code = 502
    elif error_message:
        response.status_code = 500

    if error_message:
        logger.warning("SQL agent returned an error for the requested dataset")

    return ChatResponse(
        success=result["success"],
        dataset_id=request.dataset_id,
        question=result["question"],
        answer=result["answer"],
        generated_sql=result.get("generated_sql"),
        tool_calls=result.get("tool_calls", []),
        error=error_message,
    )
