"""
intent.py — Intent classification using the configured LLM.

Possible intents:
  - greeting      : casual hello / hi / hey
  - inquiry       : product, pricing, feature, or policy questions
  - high_intent   : user wants to sign up, try, buy, or start
  - collecting    : user is providing lead details (name / email / platform)
  - post_capture  : lead already captured, general follow-up
"""

from langchain_core.messages import HumanMessage, SystemMessage


# ---- system prompt for the classifier ----
_SYSTEM_PROMPT = """\
You are an intent classifier for AutoStream, an AI-powered video creation SaaS.

Classify the user's LATEST message into exactly ONE of the labels below.
Respond with ONLY the label — no quotes, no explanation.

Labels
------
greeting      — casual hello, hi, hey, how are you, etc.
inquiry       — any question about product, pricing, features, plans, or policies
high_intent   — user wants to sign up, try, purchase, subscribe, get started, or shows strong buying interest
collecting    — user is responding with personal details (name, email address, platform) during lead collection
post_capture  — the lead has already been captured; any follow-up conversation

Additional context supplied below:
- collecting_lead = {collecting_lead}   (True while gathering lead details)
- lead_captured   = {lead_captured}     (True after the lead tool was called)

Rules:
1. If lead_captured is True  → always return "post_capture".
2. If collecting_lead is True AND the message looks like it provides personal info
   (a name, an email, or a platform name)  → return "collecting".
3. If collecting_lead is True but the message is clearly a product question
   → return "inquiry" (the agent will answer and resume collection).
4. Otherwise classify normally among greeting / inquiry / high_intent.
"""


def classify_intent(user_message: str, collecting_lead: bool, lead_captured: bool, llm) -> str:
    """Return one of the five intent labels for *user_message*."""
    system = _SYSTEM_PROMPT.format(
        collecting_lead=collecting_lead,
        lead_captured=lead_captured,
    )
    response = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=user_message),
    ])
    # Normalise: strip whitespace, lowercase, remove quotes
    label = response.content.strip().lower().strip('"\'')
    valid = {"greeting", "inquiry", "high_intent", "collecting", "post_capture"}
    return label if label in valid else "greeting"
