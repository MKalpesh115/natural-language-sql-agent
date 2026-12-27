import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    groq_api_key: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    database_url: str = Field(min_length=1)
    max_upload_size_bytes: int = Field(default=10_485_760, gt=0)
    max_csv_rows: int = Field(default=100_000, gt=0)
    sql_result_limit: int = Field(default=100, gt=0)
    sql_query_timeout_seconds: float = Field(default=5, gt=0)
    max_agent_iterations: int = Field(default=8, gt=0)
    agent_recursion_limit: int = Field(default=32, gt=1)


settings = Settings(
    groq_api_key=os.getenv("GROQ_API_KEY", ""),
    model_name=os.getenv("MODEL_NAME", ""),
    database_url=os.getenv("DATABASE_URL", ""),
    max_upload_size_bytes=os.getenv("MAX_UPLOAD_SIZE_BYTES", "10485760"),
    max_csv_rows=os.getenv("MAX_CSV_ROWS", "100000"),
    sql_result_limit=os.getenv("SQL_RESULT_LIMIT", "100"),
    sql_query_timeout_seconds=os.getenv("SQL_QUERY_TIMEOUT_SECONDS", "5"),
    max_agent_iterations=os.getenv("MAX_AGENT_ITERATIONS", "8"),
    agent_recursion_limit=os.getenv("AGENT_RECURSION_LIMIT", "32"),
)
