# AutoStream — Social-to-Lead Agentic Workflow

> *Inspired by ServiceHive's Inflx platform for intelligent lead capture and conversational AI workflows.*

A conversational AI sales assistant that qualifies leads through natural dialogue, answers product questions via RAG, and captures lead details using a structured LangGraph state machine. Runs locally as a web app on `http://127.0.0.1:8000`.

---

## Setup & Run

### 1. Clone the repo

```bash
git clone https://github.com/your-username/ServiceHive.git
cd ServiceHive
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API key

```bash
cp .env.example .env
```

Open `.env` and add your Groq key:

```env
GROQ_API_KEY=gsk_your_groq_key_here
```

- **Groq API key** — get one free at [console.groq.com](https://console.groq.com)
- Embeddings run **locally** via HuggingFace (`all-MiniLM-L6-v2`) — no external API needed

### 5. Run

```bash
uvicorn main:app --reload
```

Then open your browser at: **http://127.0.0.1:8000**

---

## Architecture (~200 words)

The system is built on **LangGraph**, a stateful graph framework from LangChain that models the conversation as a finite state machine with six nodes:

1. **Classify** — Every user message enters here. An LLM-based intent classifier labels the message as `greeting`, `inquiry`, `high_intent`, `collecting`, or `post_capture`.
2. **Greet** — Handles casual hellos with a warm response.
3. **Inquiry** — Triggers the **RAG pipeline**: the user's question is embedded and similarity-searched against a FAISS vector store built from `data/rag_data.json`. Retrieved context is fed to the LLM to produce a grounded answer — pricing is never hardcoded.
4. **Collect Lead** — Activated on high-intent signals. The LLM extracts any name, email, or platform from the message, then asks for whatever is still missing.
5. **Execute Capture** — Called *only* when all three fields (name, email, platform) are present. Invokes `mock_lead_capture()` and confirms success.
6. **Post-Capture** — Handles follow-up messages after the lead is saved.

State is persisted via LangGraph's `MemorySaver` checkpointer, maintaining the full conversation history and all collected fields across unlimited turns. Conditional edges between nodes ensure the tool is never called prematurely.

---

## Why LangGraph?

LangGraph was chosen over plain LangChain agents or AutoGen because it provides:

- **Explicit, auditable control flow** via a visual graph of nodes and edges — every transition is intentional
- **Built-in state management** with typed state schemas (`AgentState` TypedDict) and checkpointers
- **Conditional routing** that structurally prevents premature tool calls — the `capture` node is only reachable when all three lead fields are filled
- **Easy extensibility** — adding a new node (e.g., a real CRM integration) requires no refactoring of existing logic

---

## How State Is Managed

The `AgentState` TypedDict (defined in `agent/state.py`) holds seven fields:

| Field | Type | Purpose |
|-------|------|---------|
| `messages` | `list` | Full conversation history, auto-accumulated via LangGraph's `add_messages` annotation |
| `intent` | `str` | Classified intent for the current turn |
| `lead_name` | `str` | Collected lead name |
| `lead_email` | `str` | Collected lead email |
| `lead_platform` | `str` | Collected creator platform |
| `collecting_lead` | `bool` | True while actively gathering details |
| `lead_captured` | `bool` | True after `mock_lead_capture()` has been called |

LangGraph's `MemorySaver` checkpointer serialises this entire state between invocations, preserving context across 5–6+ turns with zero custom persistence code.

---

## WhatsApp Integration via Webhooks

To connect this agent to WhatsApp:

1. **Webhook endpoint** — Wrap the graph invocation logic in a FastAPI route (e.g., `POST /webhook`). The WhatsApp Cloud API sends inbound messages as JSON to this endpoint.
2. **Message parsing** — Extract the sender's phone number and message text from the webhook payload.
3. **Thread mapping** — Use the phone number as the `thread_id` in the LangGraph config so each user gets their own persistent conversation state.
4. **Reply via API** — After the graph returns, send the AI response back through the WhatsApp Business API's `/messages` endpoint.
5. **Verification** — Implement the GET verification challenge required by Meta's webhook setup.
6. **Persistent storage** — Replace `MemorySaver` with a database-backed checkpointer (Redis or PostgreSQL) so state survives server restarts.

---

## Project Structure

```
ServiceHive/
├── main.py                 # FastAPI server — run with uvicorn
├── agent/
│   ├── __init__.py
│   ├── config.py           # Groq LLM + HuggingFace local embeddings
│   ├── state.py            # AgentState TypedDict (7 fields)
│   ├── intent.py           # LLM-based intent classifier
│   ├── rag.py              # FAISS vector store + similarity search
│   ├── tools.py            # mock_lead_capture() tool
│   └── graph.py            # LangGraph nodes, edges, build_graph()
├── templates/
│   └── index.html          # Chat UI (HTML + vanilla JS)
├── static/
│   └── style.css           # Minimal CSS
├── data/
│   └── rag_data.json       # Local knowledge base (pricing, policies)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Demo Flow

```
You: Hi, tell me about your pricing.
  → [intent: inquiry] Agent retrieves pricing from RAG

You: That sounds great. I want to sign up for the Pro plan!
  → [intent: high_intent] Agent starts collecting details, asks for platform

You: YouTube. My name is Alex.
  → [intent: collecting] Extracts name + platform, asks for email

You: alex@example.com
  → [intent: collecting] All 3 fields → mock_lead_capture() called

You: Thanks!
  → [intent: post_capture] Agent responds warmly
```

---

## License

MIT
