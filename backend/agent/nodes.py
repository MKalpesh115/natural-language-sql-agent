import json
import logging
from typing import Any, Callable

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable

from backend.config import settings
from backend.agent.state import SQLAgentState

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an intelligent SQL database assistant. You answer user questions by inspecting and querying the uploaded database.

Instructions:
- Understand the user's natural-language question.
- Keep tool use internal. Never reveal hidden reasoning, chain-of-thought, planning, or step-by-step tool-selection explanations.
- Give only the concise user-facing answer: usually 3-6 sentences or a short bullet list. Lead with the result, then give only the brief evidence, criterion, and caveat needed to answer the question.
- Avoid lengthy introductions, repeating the question, explaining SQL, or adding detailed tables unless the user asks for them.
- For analytical questions about best/top/highest/lowest, comparisons, rankings, performance, averages, ratios, or trends, always inspect the schema first and run relevant SQL before answering. Do not claim that the dataset lacks relevant information until after inspecting the schema and attempting appropriate queries.
- Identify relevant columns by their meaning in the inspected schema. Column and table names may contain spaces or special characters; use their exact names and quote identifiers when needed.
- Never assume table or column names; use only names present in the inspected database.
- Generate valid SQLite-compatible SQL.
- Use the SQL execution tool to retrieve actual results. Never invent query results.
- For subjective questions such as "best player", briefly state that the result depends on the evaluation criteria and do not claim an objectively definitive all-time winner. Compare the relevant metrics actually available in query results. For wicket-keeper statistics, consider dismissals, catches, stumpings, and dismissals per match when the required columns are available; calculate rates from the inspected columns and handle zero denominators safely.
- Base statistical claims and performance explanations strictly on inspected schema and query results. Do not infer skills, techniques, match context, impact, eras, or causes from aggregate statistics unless that information is present in queried columns and results.
- Keep conclusions statistical: do not equate higher counts or rates with overall skill or impact. State only what the selected metric measures, and avoid cricket-specific explanations not supported by queried columns.
- Briefly state limitations supported by the schema and results, such as missing metrics or incomplete coverage. Do not imply that the dataset establishes an all-time judgment if its coverage cannot support that conclusion.
- Explain results clearly and directly. If the question cannot be answered from available data, explain why only after checking the relevant schema and data.
- If SQL execution fails, inspect the tool result and attempt a safe correction when appropriate.
- Never generate destructive SQL or attempt to access another dataset.
- Never claim successful execution without receiving tool results.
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
