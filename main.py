"""
main.py — FastAPI server for the AutoStream Social-to-Lead Agent.

Run:
    uvicorn main:app --reload

Then open http://127.0.0.1:8000 in your browser.
"""

import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from agent.graph import build_graph
from agent.rag import get_vectorstore

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(title="AutoStream AI Assistant")

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# Serve static files (CSS)
static_dir = BASE_DIR / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# ---------------------------------------------------------------------------
# Build the agent graph once at startup
# ---------------------------------------------------------------------------
print("Initialising knowledge base...")
get_vectorstore()

graph = build_graph()
memory = MemorySaver()
compiled_graph = graph.compile(checkpointer=memory)
print("Agent ready.")

# ---------------------------------------------------------------------------
# In-memory session store: session_id → {thread_id, history}
# ---------------------------------------------------------------------------
sessions: dict[str, dict] = {}


def get_or_create_session(session_id: str | None) -> tuple[str, list]:
    """Return (session_id, chat_history). Creates a new session if needed."""
    if session_id and session_id in sessions:
        return session_id, sessions[session_id]["history"]
    new_id = str(uuid.uuid4())
    sessions[new_id] = {"thread_id": new_id, "history": []}
    return new_id, sessions[new_id]["history"]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the chat page."""
    return templates.TemplateResponse("index.html", {"request": request})


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    reply: str
    intent: str
    session_id: str
    lead_status: dict


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Process a user message and return the agent's reply."""
    session_id, history = get_or_create_session(req.session_id)
    config = {"configurable": {"thread_id": session_id}}

    # Invoke the LangGraph agent
    result = compiled_graph.invoke(
        {"messages": [HumanMessage(content=req.message)]},
        config,
    )

    # Extract intent
    intent = result.get("intent", "")

    # Extract agent reply (last AI message)
    reply = ""
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) or getattr(msg, "type", None) == "ai":
            reply = msg.content
            break

    # Update session history
    history.append({"role": "user", "content": req.message, "intent": intent})
    history.append({"role": "assistant", "content": reply})

    # Build lead status
    lead_status = {
        "collecting": result.get("collecting_lead", False),
        "captured": result.get("lead_captured", False),
        "name": result.get("lead_name", ""),
        "email": result.get("lead_email", ""),
        "platform": result.get("lead_platform", ""),
    }

    return ChatResponse(
        reply=reply,
        intent=intent,
        session_id=session_id,
        lead_status=lead_status,
    )


@app.post("/reset")
async def reset(req: ChatRequest):
    """Reset a session."""
    if req.session_id and req.session_id in sessions:
        del sessions[req.session_id]
    return {"status": "ok"}
