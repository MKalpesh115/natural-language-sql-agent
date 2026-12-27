import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from sqlalchemy import Column, Float, ForeignKey, Integer, MetaData, Table, create_engine, insert
from sqlalchemy.engine import URL

from backend.config import settings
import backend.services.csv_service as csv_service
from backend.services.csv_service import DatasetNotFoundError, process_uploaded_csv
from backend.tools.schema_tool import get_database_schema, get_database_schema_tool
from backend.tools.sql_tool import execute_sql, execute_sql_tool


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    dataset_id: str


class DatabaseToolsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary_directory = tempfile.TemporaryDirectory(prefix="database-tools-")
        cls.uploads_dir = Path(cls.temporary_directory.name)
        cls.original_uploads_dir = csv_service.UPLOADS_DIR
        csv_service.UPLOADS_DIR = cls.uploads_dir

        dataset_content = io.StringIO(newline="")
        writer = csv.writer(dataset_content)
        writer.writerow(["dept_id", "department"])
        writer.writerows([[10, "Engineering"], [20, "Sales"]])
        dataset = process_uploaded_csv(
            content=dataset_content.getvalue().encode("utf-8"),
            filename="Departments.csv",
            max_upload_size_bytes=10_000,
            max_csv_rows=100,
            uploads_dir=cls.uploads_dir,
        )
        cls.dataset_id = dataset["dataset_id"]
        database_path = cls.uploads_dir / f"{cls.dataset_id}.sqlite3"
        engine = create_engine(URL.create("sqlite", database=str(database_path)))
        metadata = MetaData()
        Table("departments", metadata, autoload_with=engine)
        employees = Table(
            "employees",
            metadata,
            Column("employee_id", Integer, primary_key=True),
            Column("department_id", Integer, ForeignKey("departments.dept_id")),
            Column("salary", Float),
        )
        metadata.create_all(engine)
        with engine.begin() as connection:
            connection.execute(
                insert(employees),
                [
                    {"employee_id": 1, "department_id": 10, "salary": 100.0},
                    {"employee_id": 2, "department_id": 10, "salary": 150.0},
                    {"employee_id": 3, "department_id": 20, "salary": 80.0},
                ],
            )
        engine.dispose()

    @classmethod
    def tearDownClass(cls) -> None:
        csv_service.UPLOADS_DIR = cls.original_uploads_dir
        cls.temporary_directory.cleanup()

    def test_schema_lists_tables_columns_types_and_relationships(self) -> None:
        schema = get_database_schema(self.dataset_id)
        self.assertTrue(schema["success"])
        self.assertEqual(
            {table["name"] for table in schema["tables"]},
            {"departments", "employees"},
        )
        departments = next(
            table for table in schema["tables"] if table["name"] == "departments"
        )
        employees = next(
            table for table in schema["tables"] if table["name"] == "employees"
        )
        self.assertEqual(departments["columns"][0]["name"], "dept_id")
        self.assertIn("INTEGER", departments["columns"][0]["type"].upper())
        self.assertEqual(employees["primary_keys"], ["employee_id"])
        self.assertEqual(len(schema["relationships"]), 1)
        self.assertNotIn("path", schema)

    def test_select_aggregate_group_by_and_join_queries(self) -> None:
        basic = execute_sql(
            self.dataset_id,
            "SELECT dept_id, department FROM departments ORDER BY dept_id",
        )
        self.assertTrue(basic["success"])
        self.assertEqual(basic["row_count"], 2)

        average = execute_sql(
            self.dataset_id,
            "SELECT AVG(salary) AS average_salary FROM employees",
        )
        self.assertTrue(average["success"])
        self.assertEqual(average["rows"][0]["average_salary"], 110.0)

        grouped = execute_sql(
            self.dataset_id,
            "SELECT department_id, COUNT(*) AS headcount "
            "FROM employees GROUP BY department_id ORDER BY department_id",
        )
        self.assertTrue(grouped["success"])
        self.assertEqual(grouped["row_count"], 2)

        joined = execute_sql(
            self.dataset_id,
            "SELECT d.department, AVG(e.salary) AS avg_salary "
            "FROM departments d JOIN employees e "
            "ON e.department_id = d.dept_id "
            "GROUP BY d.department ORDER BY d.department",
        )
        self.assertTrue(joined["success"])
        self.assertEqual(joined["row_count"], 2)
        json.dumps(joined)

    def test_row_limit_and_truncation(self) -> None:
        result = execute_sql(
            self.dataset_id,
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL "
            "SELECT x + 1 FROM n WHERE x < 105) SELECT x FROM n",
        )
        self.assertTrue(result["success"])
        self.assertEqual(result["row_count"], 100)
        self.assertTrue(result["truncated"])

    def test_query_timeout(self) -> None:
        original_timeout = settings.sql_query_timeout_seconds
        settings.sql_query_timeout_seconds = 0.000001
        try:
            result = execute_sql(
                self.dataset_id,
                "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL "
                "SELECT x + 1 FROM n WHERE x < 100000000) "
                "SELECT COUNT(*) AS total FROM n",
            )
        finally:
            settings.sql_query_timeout_seconds = original_timeout
        self.assertFalse(result["success"])
        self.assertIn("time limit", result["error"])

    def test_write_multi_statement_and_metadata_queries_are_rejected(self) -> None:
        queries = [
            "DELETE FROM employees",
            "DROP TABLE employees",
            "SELECT 1; SELECT 2",
            "SELECT * FROM __dataset_metadata__",
        ]
        for query in queries:
            with self.subTest(query=query):
                result = execute_sql(self.dataset_id, query)
                self.assertFalse(result["success"])
                self.assertIsNotNone(result["error"])
                self.assertEqual(result["row_count"], 0)

        still_available = execute_sql(self.dataset_id, "SELECT COUNT(*) AS total FROM employees")
        self.assertTrue(still_available["success"])
        self.assertEqual(still_available["rows"][0]["total"], 3)

    def test_invalid_sql_table_and_dataset_ids_return_safe_errors(self) -> None:
        invalid_sql = execute_sql(self.dataset_id, "SELECT FROM")
        self.assertFalse(invalid_sql["success"])

        invalid_table = execute_sql(self.dataset_id, "SELECT * FROM no_such_table")
        self.assertFalse(invalid_table["success"])
        self.assertIn("unknown table", invalid_table["error"])

        invalid_dataset = execute_sql("not-a-uuid", "SELECT 1")
        self.assertFalse(invalid_dataset["success"])
        self.assertEqual(invalid_dataset["error"], "Dataset not found or not available.")
        with self.assertRaises(DatasetNotFoundError):
            get_database_schema("not-a-uuid")

    def test_langgraph_injects_dataset_id_outside_model_tool_schema(self) -> None:
        self.assertNotIn("dataset_id", get_database_schema_tool.args)
        self.assertEqual(set(execute_sql_tool.args), {"query"})

        graph = StateGraph(AgentState)
        graph.add_node(
            "tools",
            ToolNode([get_database_schema_tool, execute_sql_tool]),
        )
        graph.add_edge(START, "tools")
        graph.add_edge("tools", END)
        compiled_graph = graph.compile()
        result = compiled_graph.invoke(
            {
                "dataset_id": self.dataset_id,
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "get_database_schema",
                                "args": {},
                                "id": "schema-call",
                                "type": "tool_call",
                            },
                            {
                                "name": "execute_readonly_sql",
                                "args": {"query": "SELECT COUNT(*) AS total FROM employees"},
                                "id": "sql-call",
                                "type": "tool_call",
                            },
                        ],
                    )
                ],
            }
        )
        self.assertEqual(len(result["messages"]), 3)
        self.assertIn("employees", str(result["messages"][1].content))
        self.assertIn("3", str(result["messages"][2].content))


if __name__ == "__main__":
    unittest.main()
