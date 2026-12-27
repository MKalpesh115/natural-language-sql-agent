import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import requests
from streamlit.testing.v1 import AppTest

from frontend.app import BackendAPIError, request_json


APP_PATH = Path(__file__).resolve().parents[1] / "frontend" / "app.py"


class FakeResponse:
    def __init__(self, status_code: int, payload=None, invalid_json: bool = False) -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self.payload = payload
        self.invalid_json = invalid_json

    def json(self):
        if self.invalid_json:
            raise ValueError("invalid json")
        return self.payload


class FakeBackend:
    def __init__(self) -> None:
        self.datasets: list[dict[str, object]] = []
        self.schemas: dict[str, dict[str, object]] = {}
        self.fail_upload = False

    def add_dataset(self, filename: str, table_name: str) -> str:
        dataset_id = str(uuid4())
        dataset = {
            "dataset_id": dataset_id,
            "original_filename": filename,
            "table_name": table_name,
            "row_count": 2,
            "column_names": ["department", "salary"],
            "inferred_column_types": {"department": "TEXT", "salary": "INTEGER"},
            "database_status": "ready",
            "created_at": "2026-01-01T00:00:00+00:00",
        }
        self.datasets.append(dataset)
        self.schemas[dataset_id] = {
            "success": True,
            "dataset_id": dataset_id,
            "tables": [
                {
                    "name": table_name,
                    "columns": [
                        {
                            "name": "department",
                            "type": "TEXT",
                            "nullable": True,
                            "primary_key": False,
                        },
                        {
                            "name": "salary",
                            "type": "INTEGER",
                            "nullable": True,
                            "primary_key": False,
                        },
                    ],
                    "primary_keys": [],
                    "foreign_keys": [],
                }
            ],
            "relationships": [],
            "error": None,
        }
        return dataset_id

    def request(self, method: str, url: str, **kwargs):
        if url.endswith("/health"):
            return FakeResponse(
                200,
                {"status": "healthy", "service": "Natural Language SQL Agent"},
            )
        if url.endswith("/datasets") and method == "GET":
            return FakeResponse(200, {"datasets": self.datasets})
        if url.endswith("/upload-csv") and method == "POST":
            if self.fail_upload:
                return FakeResponse(415, {"detail": "Only files with a .csv extension are accepted."})
            filename = kwargs["files"]["file"][0]
            dataset_id = self.add_dataset(filename, "salaries")
            return FakeResponse(
                201,
                {
                    "success": True,
                    "dataset_id": dataset_id,
                    "original_filename": filename,
                    "table_name": "salaries",
                    "row_count": 2,
                    "columns": ["department", "salary"],
                    "message": "CSV uploaded and database created successfully.",
                },
            )
        if url.endswith("/schema") and method == "GET":
            dataset_id = url.split("/")[-2]
            if dataset_id not in self.schemas:
                return FakeResponse(404, {"detail": "Dataset not found."})
            return FakeResponse(200, self.schemas[dataset_id])
        if url.endswith("/chat") and method == "POST":
            request_data = kwargs["json"]
            return FakeResponse(
                200,
                {
                    "success": True,
                    "dataset_id": request_data["dataset_id"],
                    "question": request_data["question"],
                    "answer": "The average salary is 55000.",
                    "internal_reasoning": "Internal plan must not appear in chat.",
                    "intermediate_messages": [
                        {"content": "Internal schema and tool messages."}
                    ],
                    "generated_sql": "SELECT AVG(salary) FROM salaries",
                    "tool_calls": [
                        {
                            "tool_name": "execute_readonly_sql",
                            "query": "SELECT AVG(salary) FROM salaries",
                            "result": {"success": True, "row_count": 1},
                        }
                    ],
                    "error": None,
                },
            )
        raise AssertionError(f"Unexpected API request: {method} {url}")


class FrontendTests(unittest.TestCase):
    def test_upload_chat_and_dataset_switch_clear_history(self) -> None:
        backend = FakeBackend()
        with patch("requests.request", side_effect=backend.request):
            app = AppTest.from_file(str(APP_PATH)).run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.title[0].value, "Natural Language SQL Agent")

            app.get("file_uploader")[0].set_value(
                ("salaries.csv", b"department,salary\nSales,50000\n", "text/csv")
            ).run()
            app.get("button")[0].click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertIsNotNone(app.session_state["active_dataset_id"])
            self.assertTrue(app.session_state["dataset_schema"]["success"])

            app.get("chat_input")[0].set_value("What is the average salary?").run()
            self.assertEqual(len(app.exception), 0)
            history = app.session_state["chat_history"]
            self.assertEqual([message["role"] for message in history], ["user", "assistant"])
            self.assertIn("average salary", history[1]["answer"])
            self.assertNotIn("internal_reasoning", history[1])
            self.assertNotIn("intermediate_messages", history[1])
            self.assertIn("AVG", history[1]["generated_sql"])
            self.assertTrue(history[1]["tool_calls"])
            rendered_markdown = "\n".join(element.value for element in app.markdown)
            self.assertIn("The average salary is 55000.", rendered_markdown)
            self.assertNotIn("Internal plan must not appear in chat.", rendered_markdown)

            other_dataset_id = backend.add_dataset("other.csv", "other_data")
            app.run()
            app.selectbox[0].set_value(other_dataset_id).run()
            self.assertEqual(app.session_state["active_dataset_id"], other_dataset_id)
            self.assertEqual(app.session_state["chat_history"], [])
            self.assertEqual(
                app.session_state["schema_dataset_id"],
                other_dataset_id,
            )

    def test_backend_and_upload_errors_are_displayed(self) -> None:
        backend = FakeBackend()
        backend.fail_upload = True
        with patch("requests.request", side_effect=backend.request):
            app = AppTest.from_file(str(APP_PATH)).run()
            app.get("file_uploader")[0].set_value(
                ("bad.csv", b"not really csv", "text/csv")
            ).run()
            app.get("button")[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(
            any("Only CSV files are accepted" in element.value for element in app.error)
        )

        with patch(
            "requests.request",
            side_effect=requests.ConnectionError("backend unavailable"),
        ):
            unavailable = AppTest.from_file(str(APP_PATH)).run()
        self.assertEqual(len(unavailable.exception), 0)
        self.assertTrue(
            any("Cannot reach the FastAPI backend" in element.value for element in unavailable.error)
        )

    def test_invalid_json_and_http_errors_are_friendly(self) -> None:
        with patch(
            "requests.request",
            return_value=FakeResponse(200, invalid_json=True),
        ):
            with self.assertRaisesRegex(BackendAPIError, "invalid response"):
                request_json("GET", "/health")

        with patch(
            "requests.request",
            return_value=FakeResponse(413, {"detail": "too large"}),
        ):
            with self.assertRaisesRegex(BackendAPIError, "upload size or row limit"):
                request_json("POST", "/upload-csv")


if __name__ == "__main__":
    unittest.main()
