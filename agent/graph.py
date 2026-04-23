"""
graph.py — LangGraph state-machine that wires every capability together.

Nodes
-----
classify        → classifies user intent and updates state
handle_greeting → responds to casual greetings
handle_inquiry  → retrieves from RAG and generates an answer
collect_lead    → extracts lead details from the message & asks for missing ones
execute_capture → calls mock_lead_capture once all 3 fields are present
handle_post     → friendly follow-up after lead is already captured

Edges (conditional routing)
---------------------------
classify ──► greeting     → handle_greeting → END
           ► inquiry      → handle_inquiry  → END
           ► high_intent  → collect_lead    → (complete? → execute_capture → END)
           ► collecting   → collect_lead    →  ...same...
           ► post_capture → handle_post     → END
"""

import json
import re
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from agent.config import get_llm
from agent.intent import classify_intent
from agent.rag import retrieve
from agent.state import AgentState
from agent.tools import mock_lead_capture

# ---------------------------------------------------------------------------
# Shared LLM instance (created once when the module loads)
# ---------------------------------------------------------------------------
_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = get_llm()
    return _llm


# ===================================================================
# 1. CLASSIFY — entry node for every user turn
# ===================================================================

def classify_node(state: AgentState) -> dict:
    """Classify the latest user message and store the intent in state."""
    # Grab the last human message
    last_msg = ""
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage) or getattr(m, "type", None) == "human":
            last_msg = m.content
            break

    intent = classify_intent(
        user_message=last_msg,
        collecting_lead=state.get("collecting_lead", False),
        lead_captured=state.get("lead_captured", False),
        llm=_get_llm(),
    )
    return {"intent": intent}


# ===================================================================
# 2. HANDLE GREETING
# ===================================================================

def handle_greeting(state: AgentState) -> dict:
    """Respond to a casual greeting."""
    llm = _get_llm()
    response = llm.invoke([
        SystemMessage(content=(
            "You are a friendly sales assistant for AutoStream, an AI-powered "
            "video creation platform. The user just greeted you. Respond warmly "
            "and briefly, then ask how you can help them today. Keep it to 1-2 "
            "sentences. Do NOT list pricing unless asked."
        )),
        HumanMessage(content=state["messages"][-1].content),
    ])
    return {"messages": [AIMessage(content=response.content)]}


# ===================================================================
# 3. HANDLE INQUIRY — RAG-powered
# ===================================================================

def handle_inquiry(state: AgentState) -> dict:
    """Retrieve from the knowledge base and answer product questions."""
    last_msg = ""
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage) or getattr(m, "type", None) == "human":
            last_msg = m.content
            break

    # RAG retrieval
    context = retrieve(last_msg)

    llm = _get_llm()
    response = llm.invoke([
        SystemMessage(content=(
            "You are a helpful sales assistant for AutoStream. Answer the "
            "user's question using ONLY the context below. Be natural, concise, "
            "and friendly. If the context doesn't cover the question, say you "
            "don't have that information and suggest contacting support.\n\n"
            f"--- RETRIEVED CONTEXT ---\n{context}\n--- END CONTEXT ---"
        )),
        HumanMessage(content=last_msg),
    ])
    return {"messages": [AIMessage(content=response.content)]}


# ===================================================================
# 4. COLLECT LEAD — extract details & ask for missing ones
# ===================================================================

_EXTRACT_PROMPT = """\
Extract lead details from the user's latest message.
Look for any of: name, email, platform (YouTube, Instagram, TikTok, etc.).

Currently known details:
- Name: {name}
- Email: {email}
- Platform: {platform}

User message: "{message}"

Return ONLY valid JSON with newly found fields. Examples:
{{"name": "Jane"}}
{{"email": "jane@mail.com", "platform": "YouTube"}}
{{}}

If nothing new is found return {{}}.
JSON:"""


def _parse_json(text: str) -> dict:
    """Robustly extract a JSON object from LLM output."""
    # Strip markdown fences if present
    text = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find first { ... }
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return {}


def collect_lead(state: AgentState) -> dict:
    """Extract any new lead details, then ask for the next missing field."""
    llm = _get_llm()

    # --- get the latest user message ---
    last_msg = ""
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage) or getattr(m, "type", None) == "human":
            last_msg = m.content
            break

    # Current known values
    name = state.get("lead_name", "")
    email = state.get("lead_email", "")
    platform = state.get("lead_platform", "")

    # --- extract new details via LLM ---
    extract_response = llm.invoke([
        SystemMessage(content="You are a data extraction assistant. Return ONLY JSON."),
        HumanMessage(content=_EXTRACT_PROMPT.format(
            name=name or "not provided",
            email=email or "not provided",
            platform=platform or "not provided",
            message=last_msg,
        )),
    ])
    extracted = _parse_json(extract_response.content)

    # Merge extracted values into state
    if extracted.get("name"):
        name = extracted["name"]
    if extracted.get("email"):
        email = extracted["email"]
    if extracted.get("platform"):
        platform = extracted["platform"]

    # --- determine missing fields ---
    missing = []
    if not name:
        missing.append("name")
    if not email:
        missing.append("email")
    if not platform:
        missing.append("platform (e.g. YouTube, Instagram, TikTok)")

    # --- generate the agent's response ---
    if missing:
        ask_prompt = (
            "You are a friendly sales assistant for AutoStream. You are helping "
            "a potential customer get started. You need to collect a few details.\n\n"
            f"Already collected: name={name or '?'}, email={email or '?'}, "
            f"platform={platform or '?'}.\n"
            f"Still needed: {', '.join(missing)}.\n\n"
            "Write a short, natural message asking for the NEXT missing detail. "
            "If this is the first ask, also express excitement about their interest. "
            "Keep it to 1-3 sentences."
        )
        resp = llm.invoke([
            SystemMessage(content=ask_prompt),
            HumanMessage(content=last_msg),
        ])
        reply = resp.content
    else:
        # All details collected — the reply will come from execute_capture node
        reply = None

    updates: dict = {
        "lead_name": name,
        "lead_email": email,
        "lead_platform": platform,
        "collecting_lead": True,
    }
    if reply:
        updates["messages"] = [AIMessage(content=reply)]
    return updates


# ===================================================================
# 5. EXECUTE CAPTURE — call the mock tool
# ===================================================================

def execute_capture(state: AgentState) -> dict:
    """Call mock_lead_capture and confirm to the user."""
    name = state["lead_name"]
    email = state["lead_email"]
    platform = state["lead_platform"]

    # ---- TOOL CALL ----
    result = mock_lead_capture(name, email, platform)

    confirmation = (
        f"Awesome — you're all set!\n\n"
        f"I've registered your details:\n"
        f"• **Name:** {name}\n"
        f"• **Email:** {email}\n"
        f"• **Platform:** {platform}\n\n"
        f"Our team will reach out shortly with everything you need to get "
        f"started on the Pro plan. Welcome to AutoStream!"
    )
    return {
        "messages": [AIMessage(content=confirmation)],
        "lead_captured": True,
        "collecting_lead": False,
    }


# ===================================================================
# 6. HANDLE POST-CAPTURE
# ===================================================================

def handle_post(state: AgentState) -> dict:
    """Friendly follow-up after the lead has already been captured."""
    llm = _get_llm()
    last_msg = state["messages"][-1].content
    response = llm.invoke([
        SystemMessage(content=(
            "You are a friendly sales assistant for AutoStream. The user's "
            "lead details have already been captured. Answer any remaining "
            "questions helpfully, or thank them and wish them well. Be concise."
        )),
        HumanMessage(content=last_msg),
    ])
    return {"messages": [AIMessage(content=response.content)]}


# ===================================================================
# ROUTING FUNCTIONS
# ===================================================================

def route_after_classify(state: AgentState) -> str:
    """Decide which handler to invoke based on the classified intent."""
    intent = state.get("intent", "greeting")

    # Already captured → always post_capture
    if state.get("lead_captured"):
        return "post_capture"

    # Mid-collection but user asked a product question → answer first
    if state.get("collecting_lead") and intent == "inquiry":
        return "inquiry"

    # Mid-collection and user is providing details (or classified as collecting)
    if state.get("collecting_lead"):
        return "collecting"

    # Normal routing
    if intent == "high_intent":
        return "high_intent"
    if intent == "inquiry":
        return "inquiry"

    return "greeting"


def route_after_collect(state: AgentState) -> str:
    """After collecting, decide whether all details are present."""
    if state.get("lead_name") and state.get("lead_email") and state.get("lead_platform"):
        return "complete"
    return "incomplete"


# ===================================================================
# BUILD THE GRAPH
# ===================================================================

def build_graph():
    """Construct and compile the LangGraph state machine."""
    graph = StateGraph(AgentState)

    # --- add nodes ---
    graph.add_node("classify", classify_node)
    graph.add_node("greet", handle_greeting)
    graph.add_node("inquiry", handle_inquiry)
    graph.add_node("collect", collect_lead)
    graph.add_node("capture", execute_capture)
    graph.add_node("post", handle_post)

    # --- entry point ---
    graph.set_entry_point("classify")

    # --- conditional edges from classify ---
    graph.add_conditional_edges(
        "classify",
        route_after_classify,
        {
            "greeting": "greet",
            "inquiry": "inquiry",
            "high_intent": "collect",
            "collecting": "collect",
            "post_capture": "post",
        },
    )

    # --- conditional edges from collect ---
    graph.add_conditional_edges(
        "collect",
        route_after_collect,
        {
            "complete": "capture",
            "incomplete": END,
        },
    )

    # --- terminal edges ---
    graph.add_edge("greet", END)
    graph.add_edge("inquiry", END)
    graph.add_edge("capture", END)
    graph.add_edge("post", END)

    return graph
