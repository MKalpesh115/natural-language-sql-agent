from typing import Any

from langgraph.graph import MessagesState


class SQLAgentState(MessagesState):
    dataset_id: str
    agent_iterations: int
    generated_sql: str | None
    tool_call_history: list[dict[str, Any]]
    error: str | None
