from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    status: str
    service: str


class CsvUploadResponse(BaseModel):
    success: bool
    dataset_id: str
    original_filename: str
    table_name: str
    row_count: int
    columns: list[str]
    message: str


class DatasetMetadataResponse(BaseModel):
    dataset_id: str
    original_filename: str
    table_name: str
    row_count: int
    column_names: list[str]
    inferred_column_types: dict[str, str]
    database_status: str
    created_at: str


class DatasetListResponse(BaseModel):
    datasets: list[DatasetMetadataResponse]


class ColumnSchemaResponse(BaseModel):
    name: str
    type: str
    nullable: bool
    primary_key: bool


class ForeignKeySchemaResponse(BaseModel):
    name: str | None
    constrained_columns: list[str]
    referred_table: str | None
    referred_columns: list[str]


class TableSchemaResponse(BaseModel):
    name: str
    columns: list[ColumnSchemaResponse]
    primary_keys: list[str]
    foreign_keys: list[ForeignKeySchemaResponse]


class RelationshipSchemaResponse(BaseModel):
    from_table: str
    from_columns: list[str]
    to_table: str | None
    to_columns: list[str]
    name: str | None


class DatabaseSchemaResponse(BaseModel):
    success: bool
    dataset_id: str
    tables: list[TableSchemaResponse]
    relationships: list[RelationshipSchemaResponse]
    error: str | None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=10_000)

    @field_validator("dataset_id", "question")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("This field must not be blank.")
        return normalized


class ChatResponse(BaseModel):
    success: bool
    dataset_id: str
    question: str
    answer: str
    generated_sql: str | None
    tool_calls: list[dict[str, Any]]
    error: str | None
