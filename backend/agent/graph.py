import logging
from typing import Any
from uuid import UUID

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.runnables import Runnable

from backend.agent.nodes import (
    create_agent_node,
    iteration_limit_node,
    safe_tool_error,
)
from backend.agent.state import SQLAgentState
from backend.config import settings
from backend.services.csv_service import (
    DatasetNotFoundError,
    DatasetStorageError,
    resolve_dataset_database,
)
from backend.tools.schema_tool import get_database_schema_tool
from backend.tools.sql_tool import execute_sql_tool

logger = logging.getLogger(__name__)
AGENT_TOOLS = [get_database_schema_tool, execute_sql_tool]


def create_chat_model() -> ChatGroq:
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.model_name,
        temperature=0,
    )


def build_sql_agent_graph(
    model: Any | None = None,
):
    chat_model = model if model is not None else create_chat_model()
    model_with_tools: Runnable[Any, Any] = chat_model.bind_tools(AGENT_TOOLS)

    graph = StateGraph(SQLAgentState)
    graph.add_node("agent", create_agent_node(model_with_tools))
    graph.add_node(
        "tools",
        ToolNode(AGENT_TOOLS, handle_tool_errors=safe_tool_error),
    )
    graph.add_node("iteration_limit", iteration_limit_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "tools": "tools",
            "__end__": END,
            "iteration_limit": "iteration_limit",
        },
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("iteration_limit", END)
    return graph.compile()


def route_after_agent(state: SQLAgentState) -> str:
    route = tools_condition(state)
    if route == "tools" and state["agent_iterations"] >= settings.max_agent_iterations:
        return "iteration_limit"
    return route


def run_sql_agent(
    question: str,
    dataset_id: str,
    *,
    model: Any | None = None,
) -> dict[str, Any]:
    if not isinstance(question, str) or not question.strip():
        return _failure(question, "A natural-language question is required.")

    try:
        canonical_id = str(UUID(dataset_id))
        resolve_dataset_database(canonical_id)
    except (ValueError, TypeError, AttributeError, DatasetNotFoundError):
        return _failure(question, "Dataset not found or not available.")
    except DatasetStorageError:
        return _failure(question, "The dataset database could not be opened.")

    initial_state: SQLAgentState = {
        "messages": [HumanMessage(content=question.strip())],
        "dataset_id": canonical_id,
        "agent_iterations": 0,
        "generated_sql": None,
        "tool_call_history": [],
        "error": None,
    }

    try:
        graph = build_sql_agent_graph(model=model)
        result = graph.invoke(
            initial_state,
            config={"recursion_limit": settings.agent_recursion_limit},
        )
    except GraphRecursionError:
        return _failure(question, "The agent exceeded its graph recursion limit.")
    except Exception as error:
        logger.error("SQL agent graph failed (%s)", type(error).__name__)
        return _failure(question, "The SQL agent could not complete the request.")

    answer = _last_assistant_message(result.get("messages", []))
    error = result.get("error")
    if not answer and not error:
        error = "The agent did not produce a final answer."

    return {
        "success": error is None,
        "question": question,
        "answer": answer,
        "generated_sql": result.get("generated_sql"),
        "tool_calls": result.get("tool_call_history", []),
        "error": error,
    }


def _last_assistant_message(messages: list[Any]) -> str:
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            return ""
        if isinstance(message, AIMessage):
            if message.tool_calls:
                continue
            content = message.content
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                return "\n".join(
                    part["text"]
                    for part in content
                    if isinstance(part, dict)
                    and part.get("type") == "text"
                    and isinstance(part.get("text"), str)
                ).strip()
            return ""
    return ""


def _failure(question: str, message: str) -> dict[str, Any]:
    return {
        "success": False,
        "question": question,
        "answer": "",
        "generated_sql": None,
        "tool_calls": [],
        "error": message,
    }
