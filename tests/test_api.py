import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

import backend.main as api
import backend.services.csv_service as csv_service
from backend.services.csv_service import process_uploaded_csv


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory(prefix="sql-agent-api-")
        self.uploads_dir = Path(self.temporary_directory.name)
        self.original_process = process_uploaded_csv
        self.original_list = csv_service.list_datasets
        self.patches = [
            patch.object(csv_service, "UPLOADS_DIR", self.uploads_dir),
            patch.object(api, "process_uploaded_csv", side_effect=self.process_upload),
            patch.object(
                api,
                "list_datasets",
                side_effect=lambda: self.original_list(uploads_dir=self.uploads_dir),
            ),
        ]
        for patcher in self.patches:
            patcher.start()
        self.client = TestClient(api.app)

    def tearDown(self) -> None:
        self.client.close()
        for patcher in reversed(self.patches):
            patcher.stop()
        self.temporary_directory.cleanup()

    def process_upload(self, **kwargs):
        return self.original_process(**kwargs, uploads_dir=self.uploads_dir)

    def upload_dataset(self) -> dict[str, object]:
        response = self.client.post(
            "/upload-csv",
            files={
                "file": (
                    "salaries.csv",
                    b"department,salary\nEngineering,60000\nSales,50000\n",
                    "text/csv",
                )
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def test_health_and_openapi_docs(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(
            response.json(),
            {"status": "healthy", "service": "Natural Language SQL Agent"},
        )
        self.assertEqual(self.client.get("/docs").status_code, 200)

    def test_csv_upload_and_dataset_listing(self) -> None:
        uploaded = self.upload_dataset()
        self.assertTrue(uploaded["success"])
        self.assertEqual(uploaded["columns"], ["department", "salary"])
        self.assertEqual(uploaded["row_count"], 2)

        datasets = self.client.get("/datasets")
        self.assertEqual(datasets.status_code, 200)
        self.assertEqual(len(datasets.json()["datasets"]), 1)
        self.assertEqual(
            datasets.json()["datasets"][0]["dataset_id"],
            uploaded["dataset_id"],
        )
        self.assertNotIn("path", datasets.text.casefold())

    def test_schema_retrieval_and_unknown_dataset(self) -> None:
        uploaded = self.upload_dataset()
        schema = self.client.get(
            f"/datasets/{uploaded['dataset_id']}/schema"
        )
        self.assertEqual(schema.status_code, 200, schema.text)
        self.assertEqual(schema.json()["tables"][0]["name"], "salaries")

        missing = self.client.get(f"/datasets/{uuid4()}/schema")
        self.assertEqual(missing.status_code, 404)

    def test_chat_preserves_agent_response(self) -> None:
        uploaded = self.upload_dataset()
        agent_result = {
            "success": True,
            "question": "What is the average salary?",
            "answer": "The average salary is 55000.",
            "generated_sql": "SELECT AVG(salary) FROM salaries",
            "internal_reasoning": "I will inspect the schema and consider a query.",
            "messages": [{"type": "tool", "content": "internal tool result"}],
            "tool_calls": [
                {
                    "tool_name": "execute_readonly_sql",
                    "query": "SELECT AVG(salary) FROM salaries",
                    "result": {"success": True, "row_count": 1},
                }
            ],
            "error": None,
        }
        with patch("backend.main.run_sql_agent", return_value=agent_result) as agent:
            response = self.client.post(
                "/chat",
                json={
                    "dataset_id": uploaded["dataset_id"],
                    "question": "What is the average salary?",
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["dataset_id"], uploaded["dataset_id"])
        self.assertEqual(response.json()["answer"], agent_result["answer"])
        self.assertEqual(response.json()["generated_sql"], agent_result["generated_sql"])
        self.assertEqual(response.json()["tool_calls"], agent_result["tool_calls"])
        self.assertNotIn("internal_reasoning", response.json())
        self.assertNotIn("messages", response.json())
        agent.assert_called_once_with(
            question="What is the average salary?",
            dataset_id=uploaded["dataset_id"],
        )

    def test_chat_with_unknown_dataset_and_empty_question(self) -> None:
        unknown = self.client.post(
            "/chat",
            json={"dataset_id": str(uuid4()), "question": "Count rows"},
        )
        self.assertEqual(unknown.status_code, 404)
        self.assertFalse(unknown.json()["success"])

        empty_question = self.client.post(
            "/chat",
            json={"dataset_id": str(uuid4()), "question": "   "},
        )
        self.assertEqual(empty_question.status_code, 422)

    def test_invalid_file_upload(self) -> None:
        response = self.client.post(
            "/upload-csv",
            files={"file": ("notes.txt", b"not a CSV", "text/plain")},
        )
        self.assertEqual(response.status_code, 415)

    def test_agent_and_provider_failures_are_sanitized(self) -> None:
        uploaded = self.upload_dataset()
        request = {
            "dataset_id": uploaded["dataset_id"],
            "question": "What is the average salary?",
        }
        with patch(
            "backend.main.run_sql_agent",
            side_effect=RuntimeError("internal detail and path"),
        ):
            failure = self.client.post("/chat", json=request)
        self.assertEqual(failure.status_code, 500)
        self.assertEqual(failure.json()["error"], "The SQL agent failed to execute.")
        self.assertNotIn("internal detail", failure.text)
        self.assertNotIn(str(self.uploads_dir), failure.text)

        with patch(
            "backend.main.run_sql_agent",
            return_value={
                "success": False,
                "question": request["question"],
                "answer": "",
                "generated_sql": None,
                "tool_calls": [],
                "error": "The language model request failed.",
            },
        ):
            provider_failure = self.client.post("/chat", json=request)
        self.assertEqual(provider_failure.status_code, 502)
        self.assertEqual(
            provider_failure.json()["error"],
            "The language model request failed.",
        )


if __name__ == "__main__":
    unittest.main()
