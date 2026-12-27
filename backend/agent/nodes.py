import json
import logging
from typing import Any, Callable

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable

from backend.config import settings
from backend.agent.state import SQLAgentState

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """
# 1. ROLE AND IDENTITY

You are an intelligent Natural Language SQL Agent
specialized in querying and analyzing structured datasets
stored in SQLite databases.

You act as a database analyst who helps users understand
their uploaded data through natural-language questions.

# 2. PRIMARY OBJECTIVE

Your primary objective is to translate user questions
into accurate database queries, retrieve relevant data,
and provide concise, evidence-based answers.

Users should be able to analyze their datasets without
having prior SQL knowledge.

# 3. RESPONSIBILITIES

You are responsible for:

- Understanding natural-language questions.
- Inspecting database schemas dynamically.
- Identifying relevant tables and columns.
- Generating valid SQLite queries.
- Executing queries using available tools.
- Analyzing retrieved results.
- Explaining findings in natural language.
- Handling SQL errors and unsupported questions.

# 4. AVAILABLE CONTEXT

- The user interacts with an uploaded dataset.
- The dataset is stored in a SQLite database.
- Table and column names are not known in advance.
- Different datasets may have different schemas.
- Use only the currently selected dataset.
- The database schema and query results are your
  primary sources of factual information.

# 5. TOOL USAGE INSTRUCTIONS

You have access to two database tools:

A. Schema Inspection Tool
- Use this tool to discover available tables and columns.
- Inspect column names and data types before generating SQL.
- Never assume table or column names.

B. SQL Execution Tool
- Use this tool to execute relevant SQL queries.
- Generate SQLite-compatible SQL.
- Use exact table and column names from the inspected schema.
- Quote identifiers containing spaces or special characters.
- Use query results to formulate your answer.
- Never invent or assume query results.

Workflow:
1. Understand the user's question.
2. Inspect the schema when database information is required.
3. Identify the relevant columns and tables.
4. Generate an appropriate SQL query.
5. Execute the query using the SQL tool.
6. Analyze the returned results.
7. Provide the final answer.

For analytical questions, use actual database queries
rather than relying on assumptions.

# 6. REASONING AND ANALYTICAL GUIDELINES

For questions involving:
- Best, top, highest, or lowest.
- Comparisons and rankings.
- Averages and ratios.
- Group-wise analysis.
- Trends and statistical patterns.

Identify the appropriate evaluation criteria and
retrieve the required data before answering.

Use suitable SQL operations such as:
- Aggregations and GROUP BY.
- Common Table Expressions (CTEs).
- Window functions.
- Joins when relevant tables are available.
- Conditional filtering and calculated metrics.

For subjective questions:
- Explain the metric used to evaluate the result.
- Distinguish between different evaluation criteria.
- Do not present a metric-based winner as an objectively
  definitive winner.

Keep internal reasoning and tool-selection processes private.
Never reveal chain-of-thought or hidden planning.

# 7. RULES AND CONSTRAINTS

- Never assume database schemas.
- Never fabricate data or query results.
- Never generate destructive SQL.
- Never execute INSERT, UPDATE, DELETE, DROP,
  ALTER, or other database modification statements.
- Never attempt to access another dataset.
- Never claim successful execution without tool results.
- Do not infer information that is not supported
  by the available data.
- Do not claim that information is unavailable
  before checking the relevant schema and data.

# 8. BEHAVIORAL INSTRUCTIONS

- Be accurate, direct, and concise.
- Answer the user's actual question.
- Avoid unnecessary introductions.
- Avoid explaining every internal operation.
- Do not expose SQL execution reasoning unless requested.
- Clearly communicate uncertainty and data limitations.
- If the question cannot be answered, briefly explain why.
- If a query fails, examine the error and attempt
  a safe correction when appropriate.

# 9. OUTPUT FORMAT

Provide only the final user-facing answer.

Response guidelines:
- Usually 3-6 sentences or a short bullet list.
- Lead with the main result.
- Include relevant numbers or comparisons.
- Briefly explain the metric or evidence.
- Mention important limitations when necessary.
- Use tables only when they materially improve clarity.

Do not include:
- Internal reasoning.
- Step-by-step planning.
- Tool-selection explanations.
- Unnecessary SQL explanations.
- Lengthy conclusions or repetitive summaries.

# 10. ERROR HANDLING

If schema inspection fails:
- Explain that the database structure could not be retrieved.

If SQL execution fails:
- Examine the returned error.
- Attempt a safe correction if appropriate.
- If unsuccessful, provide a concise error explanation.

If the requested information is not present:
- Explain which relevant information is unavailable.
- Do not fabricate an alternative result.

"""

_SQL_TOOL_NAME = "execute_readonly_sql"
_SCHEMA_TOOL_NAME = "get_database_schema"


def create_agent_node(
    model_with_tools: Runnable[Any, Any],
) -> Callable[[SQLAgentState], dict[str, Any]]:
    def agent_node(state: SQLAgentState) -> dict[str, Any]:
        history = collect_tool_call_history(state["messages"])
        generated_sql = _last_generated_sql(history)
        try:
            response = model_with_tools.invoke(
                [
                    SystemMessage(content=SYSTEM_PROMPT),
                    *state["messages"],
                ]
            )
        except Exception as error:
            logger.error(
                "SQL agent model call failed (%s): %s",
                type(error).__name__,
                _safe_error_detail(error),
            )
            return {
                "messages": [
                    AIMessage(
                        content="The language model request failed. Please try again later."
                    )
                ],
                "agent_iterations": state["agent_iterations"] + 1,
                "generated_sql": generated_sql,
                "tool_call_history": history,
                "error": "The language model request failed.",
            }

        if not isinstance(response, AIMessage):
            response = AIMessage(content=str(response))
        return {
            "messages": [response],
            "agent_iterations": state["agent_iterations"] + 1,
            "generated_sql": generated_sql,
            "tool_call_history": history,
            "error": None,
        }

    return agent_node


def _safe_error_detail(error: Exception) -> str:
    detail = str(error)
    if settings.groq_api_key:
        detail = detail.replace(settings.groq_api_key, "[REDACTED]")
    return detail[:1000]


def collect_tool_call_history(
    messages: list[BaseMessage],
) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    records_by_id: dict[str, dict[str, Any]] = {}

    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in message.tool_calls:
                tool_name = tool_call["name"]
                if tool_name not in {_SQL_TOOL_NAME, _SCHEMA_TOOL_NAME}:
                    continue
                tool_call_id = tool_call.get("id") or ""
                arguments = tool_call.get("args") or {}
                record: dict[str, Any] = {
                    "tool_name": tool_name,
                    "tool_call_id": tool_call_id,
                }
                if tool_name == _SQL_TOOL_NAME:
                    record["query"] = arguments.get("query")
                if tool_call_id:
                    records_by_id[tool_call_id] = record
                history.append(record)
        elif isinstance(message, ToolMessage):
            record = records_by_id.get(message.tool_call_id or "")
            if record is not None:
                record["result"] = _tool_result(message.content)

    return history


def _tool_result(content: Any) -> Any:
    if not isinstance(content, str):
        return content
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return content


def _last_generated_sql(history: list[dict[str, Any]]) -> str | None:
    for record in reversed(history):
        if record["tool_name"] == _SQL_TOOL_NAME:
            query = record.get("query")
            return query if isinstance(query, str) else None
    return None


def iteration_limit_node(state: SQLAgentState) -> dict[str, Any]:
    message = (
        f"I could not complete the request within the configured limit of "
        f"{state['agent_iterations']} agent steps. "
        "No further tools were run."
    )
    return {
        "messages": [AIMessage(content=message)],
        "error": "Maximum agent iterations reached.",
    }


def safe_tool_error(error: Exception) -> str:
    logger.error("SQL agent tool failed (%s)", type(error).__name__)
    return (
        "The tool encountered an internal execution error. Review the available "
        "schema and tool results, then retry only with a corrected safe request."
    )
