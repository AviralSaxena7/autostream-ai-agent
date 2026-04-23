"""
state.py — Defines the AgentState schema used by every LangGraph node.

Fields
------
messages        : Full conversation history (auto-accumulated via add_messages).
intent          : Latest classified intent for the current turn.
lead_name       : Collected lead name (empty string until provided).
lead_email      : Collected lead email (empty string until provided).
lead_platform   : Collected creator platform (empty string until provided).
collecting_lead : True while the agent is actively gathering lead details.
lead_captured   : True after mock_lead_capture has been called successfully.
"""

from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    intent: str
    lead_name: str
    lead_email: str
    lead_platform: str
    collecting_lead: bool
    lead_captured: bool
