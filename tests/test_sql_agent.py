import csv
import io
import tempfile
import unittest
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from sqlalchemy import Column, Float, ForeignKey, Integer, MetaData, Table, create_engine, insert
from sqlalchemy.engine import URL

import backend.services.csv_service as csv_service
from backend.agent.nodes import SYSTEM_PROMPT
from backend.config import settings
from backend.services.csv_service import process_uploaded_csv
from backend.agent.graph import _last_assistant_message, run_sql_agent


class ScriptedModel:
    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.received_messages: list[Any] = []
        self.bound_tools: list[Any] = []

    def bind_tools(self, tools: list[Any], **kwargs: Any) -> "ScriptedModel":
        self.bound_tools = tools
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.received_messages.append(messages)
        if not self.responses:
            raise AssertionError("The test model ran out of scripted responses.")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def tool_call(
    name: str,
    arguments: dict[str, Any],
    call_id: str,
) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": arguments,
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


class SQLAgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary_directory = tempfile.TemporaryDirectory(prefix="sql-agent-")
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

        other_dataset = process_uploaded_csv(
            content=b"exclusive_value\nother-dataset-only\n",
            filename="Other.csv",
            max_upload_size_bytes=10_000,
            max_csv_rows=100,
            uploads_dir=cls.uploads_dir,
        )
        cls.other_dataset_id = other_dataset["dataset_id"]

        wicketkeeper_content = io.StringIO(newline="")
        wicketkeeper_writer = csv.writer(wicketkeeper_content)
        wicketkeeper_writer.writerow(
            [
                "Player Name",
                "Country",
                "Time Period",
                "Matches",
                "Played",
                "Dismissals",
                "Catches",
                "Stumpings",
                "Maximum Dismissals",
            ]
        )
        wicketkeeper_writer.writerows(
            [
                ["Keeper A", "Country A", "2000-2010", 100, 98, 180, 150, 30, 5],
                ["Keeper B", "Country B", "2005-2015", 80, 79, 160, 125, 35, 6],
                ["Keeper C", "Country C", "1990-2005", 150, 148, 190, 155, 35, 5],
            ]
        )
        wicketkeeper_dataset = process_uploaded_csv(
            content=wicketkeeper_content.getvalue().encode("utf-8"),
            filename="wicketkeeper data odi.csv",
            max_upload_size_bytes=10_000,
            max_csv_rows=100,
            uploads_dir=cls.uploads_dir,
        )
        cls.wicketkeeper_dataset_id = wicketkeeper_dataset["dataset_id"]

    @classmethod
    def tearDownClass(cls) -> None:
        csv_service.UPLOADS_DIR = cls.original_uploads_dir
        cls.temporary_directory.cleanup()

    def test_simple_database_question(self) -> None:
        model = ScriptedModel(
            tool_call(
                "execute_readonly_sql",
                {"query": "SELECT COUNT(*) AS department_count FROM departments"},
                "count-call",
            ),
            AIMessage(content="There are 2 departments in the uploaded dataset."),
        )
        result = run_sql_agent("How many departments are there?", self.dataset_id, model=model)
        self.assertTrue(result["success"])
        self.assertIn("2 departments", result["answer"])
        self.assertEqual(result["generated_sql"], "SELECT COUNT(*) AS department_count FROM departments")
        self.assertEqual(len(result["tool_calls"]), 1)

    def test_aggregation_and_group_by_questions(self) -> None:
        average_model = ScriptedModel(
            tool_call(
                "execute_readonly_sql",
                {"query": "SELECT AVG(salary) AS average_salary FROM employees"},
                "average-call",
            ),
            AIMessage(content="The average salary is 110."),
        )
        average = run_sql_agent(
            "What is the average salary?", self.dataset_id, model=average_model
        )
        self.assertTrue(average["success"])
        self.assertIn("110", average["answer"])

        grouped_model = ScriptedModel(
            tool_call(
                "execute_readonly_sql",
                {
                    "query": "SELECT department_id, COUNT(*) AS headcount "
                    "FROM employees GROUP BY department_id",
                },
                "group-call",
            ),
            AIMessage(content="Each department's headcount is shown in the results."),
        )
        grouped = run_sql_agent(
            "How many employees are in each department?",
            self.dataset_id,
            model=grouped_model,
        )
        self.assertTrue(grouped["success"])
        self.assertEqual(len(grouped["tool_calls"]), 1)

    def test_schema_inspection_and_join_question(self) -> None:
        model = ScriptedModel(
            tool_call("get_database_schema", {}, "schema-call"),
            tool_call(
                "execute_readonly_sql",
                {
                    "query": "SELECT d.department, AVG(e.salary) AS avg_salary "
                    "FROM departments d JOIN employees e "
                    "ON e.department_id = d.dept_id "
                    "GROUP BY d.department",
                },
                "join-call",
            ),
            AIMessage(content="The average salaries by department are available above."),
        )
        result = run_sql_agent(
            "What is the average salary for each department?",
            self.dataset_id,
            model=model,
        )
        self.assertTrue(result["success"])
        self.assertEqual(
            [call["tool_name"] for call in result["tool_calls"]],
            ["get_database_schema", "execute_readonly_sql"],
        )
        self.assertEqual(len(result["tool_calls"][1]["result"]["rows"]), 2)

    def test_subjective_best_wicketkeeper_uses_actual_comparative_metrics(self) -> None:
        query = (
            'SELECT "Player Name" AS player, "Matches" AS matches, '
            '"Dismissals" AS dismissals, "Catches" AS catches, '
            '"Stumpings" AS stumpings, '
            'CAST("Dismissals" AS REAL) / NULLIF("Matches", 0) '
            'AS dismissals_per_match '
            'FROM wicketkeeper_data_odi ORDER BY "Dismissals" DESC LIMIT 10'
        )
        model = ScriptedModel(
            tool_call("get_database_schema", {}, "best-schema-call"),
            tool_call(
                "execute_readonly_sql",
                {"query": query},
                "best-comparison-call",
            ),
            AIMessage(
                content=(
                    "There is no objectively definitive all-time best. In this dataset, "
                    "Keeper C leads in total dismissals (190), while Keeper B has the "
                    "highest dismissals-per-match rate (2.0). The dataset only supports "
                    "comparison of its recorded fields and coverage."
                )
            ),
        )

        result = run_sql_agent(
            "Who is the best wicket keeper of all time and why?",
            self.wicketkeeper_dataset_id,
            model=model,
        )

        self.assertTrue(result["success"])
        self.assertEqual(
            [call["tool_name"] for call in result["tool_calls"]],
            ["get_database_schema", "execute_readonly_sql"],
        )
        rows = result["tool_calls"][1]["result"]["rows"]
        self.assertEqual(
            [
                (
                    row["player"],
                    row["dismissals"],
                    row["catches"],
                    row["stumpings"],
                    row["dismissals_per_match"],
                )
                for row in rows
            ],
            [
                ("Keeper C", 190, 155, 35, 190 / 150),
                ("Keeper A", 180, 150, 30, 1.8),
                ("Keeper B", 160, 125, 35, 2.0),
            ],
        )
        self.assertIn("no objectively definitive", result["answer"])
        self.assertIn("Keeper C", result["answer"])
        self.assertIn("Keeper B", result["answer"])
        self.assertIn("always inspect the schema first", SYSTEM_PROMPT)
        self.assertIn("dismissals per match", SYSTEM_PROMPT)
        self.assertIn("all-time winner", SYSTEM_PROMPT)
        self.assertIn("Do not infer skills, techniques", SYSTEM_PROMPT)
        self.assertIn("do not equate higher counts or rates with overall skill or impact", SYSTEM_PROMPT)
        self.assertIn("3-6 sentences", SYSTEM_PROMPT)
        self.assertIn("Never reveal hidden reasoning", SYSTEM_PROMPT)
        self.assertIn("Player Name", model.received_messages[1][-1].content)
        self.assertIn("dismissals_per_match", model.received_messages[2][-1].content)

    def test_final_answer_omits_intermediate_tool_and_reasoning_messages(self) -> None:
        final_message = AIMessage(
            content=[
                {"type": "reasoning", "reasoning": "Private analysis must not be shown."},
                {"type": "text", "text": "Keeper B leads by dismissals per match."},
            ]
        )
        messages = [
            AIMessage(
                content="I will inspect the schema first.",
                tool_calls=[
                    {
                        "name": "get_database_schema",
                        "args": {},
                        "id": "schema-call",
                        "type": "tool_call",
                    }
                ],
            ),
            ToolMessage(content="Private schema result", tool_call_id="schema-call"),
            final_message,
        ]
        answer = _last_assistant_message(messages)
        self.assertEqual(answer, "Keeper B leads by dismissals per match.")
        self.assertNotIn("Private analysis", answer)
        self.assertNotIn("Private schema result", answer)

        unfinished_messages = [
            messages[0],
            messages[1],
        ]
        self.assertEqual(_last_assistant_message(unfinished_messages), "")

    def test_wicketkeeper_ranking_queries_available_stats(self) -> None:
        query = (
            'SELECT "Player Name" AS player, "Matches" AS matches, '
            '"Dismissals" AS dismissals, "Catches" AS catches, '
            '"Stumpings" AS stumpings, '
            'CAST("Dismissals" AS REAL) / NULLIF("Matches", 0) '
            'AS dismissals_per_match '
            'FROM wicketkeeper_data_odi '
            'ORDER BY CAST("Dismissals" AS REAL) / NULLIF("Matches", 0) DESC'
        )
        model = ScriptedModel(
            tool_call("get_database_schema", {}, "ranking-schema-call"),
            tool_call(
                "execute_readonly_sql",
                {"query": query},
                "ranking-query-call",
            ),
            AIMessage(
                content=(
                    "By dismissals per match, Keeper B ranks first at 2.0, followed "
                    "by Keeper A at 1.8 and Keeper C at about 1.27. This ranking uses "
                    "only the recorded matches and dismissals."
                )
            ),
        )

        result = run_sql_agent(
            "Rank the wicket keepers by dismissals per match and compare their records.",
            self.wicketkeeper_dataset_id,
            model=model,
        )

        self.assertTrue(result["success"])
        self.assertEqual(
            [call["tool_name"] for call in result["tool_calls"]],
            ["get_database_schema", "execute_readonly_sql"],
        )
        rows = result["tool_calls"][1]["result"]["rows"]
        self.assertEqual(
            [(row["player"], row["dismissals_per_match"]) for row in rows],
            [("Keeper B", 2.0), ("Keeper A", 1.8), ("Keeper C", 190 / 150)],
        )
        self.assertIn("Keeper B ranks first", result["answer"])

    def test_sql_error_is_observed_and_corrected(self) -> None:
        model = ScriptedModel(
            tool_call(
                "execute_readonly_sql",
                {"query": "SELECT * FROM misspelled_table"},
                "bad-query",
            ),
            tool_call(
                "execute_readonly_sql",
                {"query": "SELECT department FROM departments ORDER BY dept_id"},
                "corrected-query",
            ),
            AIMessage(content="The departments are Engineering and Sales."),
        )
        result = run_sql_agent(
            "List the departments.", self.dataset_id, model=model
        )
        self.assertTrue(result["success"])
        self.assertEqual(len(result["tool_calls"]), 2)
        self.assertIn("unknown table", result["tool_calls"][0]["result"]["error"])
        self.assertIsNone(result["tool_calls"][1]["result"]["error"])

    def test_unsupported_question_can_be_answered_without_invented_sql(self) -> None:
        model = ScriptedModel(
            AIMessage(
                content="The uploaded dataset has no date column, so I cannot answer that."
            )
        )
        result = run_sql_agent(
            "What was the total for last year?", self.dataset_id, model=model
        )
        self.assertTrue(result["success"])
        self.assertEqual(result["tool_calls"], [])
        self.assertIsNone(result["generated_sql"])

    def test_ambiguous_question_can_request_clarification(self) -> None:
        model = ScriptedModel(
            AIMessage(
                content="Which department should I use to answer your question?"
            )
        )
        result = run_sql_agent(
            "Which department has the highest value?",
            self.dataset_id,
            model=model,
        )
        self.assertTrue(result["success"])
        self.assertIn("Which department", result["answer"])
        self.assertEqual(result["tool_calls"], [])

    def test_invalid_dataset_id_is_rejected_before_model_invocation(self) -> None:
        model = ScriptedModel(AIMessage(content="This must not be used."))
        result = run_sql_agent("Count departments.", "not-a-uuid", model=model)
        self.assertFalse(result["success"])
        self.assertEqual(result["error"], "Dataset not found or not available.")
        self.assertEqual(model.received_messages, [])

    def test_model_cannot_override_trusted_dataset_id(self) -> None:
        model = ScriptedModel(
            tool_call(
                "execute_readonly_sql",
                {
                    "query": "SELECT COUNT(*) AS department_count FROM departments",
                    "dataset_id": self.other_dataset_id,
                },
                "forged-dataset-call",
            ),
            AIMessage(content="The selected dataset contains 2 departments."),
        )
        result = run_sql_agent(
            "How many departments are in this dataset?",
            self.dataset_id,
            model=model,
        )
        self.assertTrue(result["success"])
        self.assertEqual(result["tool_calls"][0]["result"]["rows"][0]["department_count"], 2)
        self.assertNotIn("dataset_id", result["tool_calls"][0])

    def test_llm_failure_and_iteration_limit_are_reported(self) -> None:
        failed_model = ScriptedModel(RuntimeError("provider failure"))
        with self.assertLogs("backend.agent.nodes", level="ERROR"):
            failure = run_sql_agent(
                "Count departments.", self.dataset_id, model=failed_model
            )
        self.assertFalse(failure["success"])
        self.assertEqual(failure["error"], "The language model request failed.")

        original_max_iterations = settings.max_agent_iterations
        settings.max_agent_iterations = 1
        try:
            looping_model = ScriptedModel(
                tool_call("get_database_schema", {}, "first-schema-call"),
                tool_call("get_database_schema", {}, "over-limit-schema-call"),
            )
            limited = run_sql_agent(
                "Inspect the database.", self.dataset_id, model=looping_model
            )
        finally:
            settings.max_agent_iterations = original_max_iterations
        self.assertFalse(limited["success"])
        self.assertEqual(limited["error"], "Maximum agent iterations reached.")

    def test_model_error_detail_is_logged_without_api_key(self) -> None:
        api_key = "test-groq-secret"
        model = ScriptedModel(
            RuntimeError(f"NotFoundError: model unavailable; key={api_key}")
        )
        original_api_key = settings.groq_api_key
        settings.groq_api_key = api_key
        try:
            with self.assertLogs("backend.agent.nodes", level="ERROR") as captured:
                result = run_sql_agent(
                    "Count departments.", self.dataset_id, model=model
                )
        finally:
            settings.groq_api_key = original_api_key

        log_output = "\n".join(captured.output)
        self.assertIn("NotFoundError: model unavailable", log_output)
        self.assertIn("[REDACTED]", log_output)
        self.assertNotIn(api_key, log_output)
        self.assertFalse(result["success"])


if __name__ == "__main__":
    unittest.main()
