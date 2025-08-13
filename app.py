# pip install streamlit strands-agents litellm python-dateutil
import json, re
import streamlit as st
from datetime import datetime, timedelta
import uuid

from strands import Agent, tool
from strands.models.litellm import LiteLLMModel

# --- Fake data ---
FAKE_ORDERS = {
    "123": {"status": "Shipped", "carrier": "UPS", "days_to_arrive": 3},
    "456": {"status": "Processing", "carrier": "USPS", "days_to_arrive": 4},
    "789": {"status": "Delivered", "carrier": "FedEx", "days_to_arrive": 0},
}

FAQ = {
    "return policy": "You can return items within 30 days in original condition.",
    "refund time": "Refunds post within 5–7 business days after inspection.",
    "shipping cost": "Standard shipping is free over $50; otherwise $5 flat."
}

# --- Tools ---
@tool
def check_order_status(order_id: str) -> str:
    data = FAKE_ORDERS.get(order_id)
    if not data:
        return "Order not found."
    return f"Order {order_id} is {data['status']} via {data['carrier']}."

@tool
def estimate_delivery(order_id: str) -> str:
    data = FAKE_ORDERS.get(order_id)
    if not data:
        return "Order not found for ETA."
    if data["status"].lower() == "delivered":
        return "Already delivered."
    eta = (datetime.now() + timedelta(days=data["days_to_arrive"])).strftime("%Y-%m-%d")
    return f"Estimated delivery: {eta} (about {data['days_to_arrive']} day(s))."

@tool
def search_faq(question: str) -> str:
    q = question.lower()
    for k, v in FAQ.items():
        if k in q:
            return v
    return "I couldn't find a matching FAQ."

@tool
def create_support_ticket(summary: str) -> str:
    ticket_id = str(uuid.uuid4())[:8]
    return f"Ticket {ticket_id} created: {summary}"

TOOL_REGISTRY = {
    "check_order_status": check_order_status,
    "estimate_delivery": estimate_delivery,
    "search_faq": search_faq,
    "create_support_ticket": create_support_ticket,
}

# --- Helpers to read Strands AgentResult and extract tool calls ---
TOOL_JSON_RE = re.compile(
    r'(\{[^{}]*"name"\s*:\s*"([^"]+)"[^{}]*"arguments"\s*:\s*\{.*?\}\s*\})',
    re.DOTALL
)

def _strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines:
            lines = lines[1:]
        s = "\n".join(lines)
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    return s.strip()

def _reply_text(reply) -> str:
    """
    Strands returns AgentResult with .message['content'] as a list of chunks.
    Pull out all 'text' fields and join them.
    """
    # AgentResult -> .message (dict) -> 'content' (list of dicts with 'text')
    msg = getattr(reply, "message", None)
    if isinstance(msg, dict) and isinstance(msg.get("content"), list):
        parts = []
        for c in msg["content"]:
            if isinstance(c, dict) and "text" in c and isinstance(c["text"], str):
                parts.append(c["text"])
        if parts:
            return "\n".join(parts)
    # Fallbacks
    if isinstance(reply, str):
        return reply
    return repr(reply)

def extract_tool_call(obj_text: str):
    """
    Return (name, args_dict) if the text contains a tool call, else (None, None).
    Handles clean JSON or JSON embedded in text/fences.
    """
    if not isinstance(obj_text, str):
        return None, None
    s = _strip_code_fences(obj_text)

    # Clean JSON object?
    try:
        data = json.loads(s)
        if isinstance(data, dict) and "name" in data and "arguments" in data:
            return data["name"], data["arguments"]
    except Exception:
        pass

    # JSON object embedded in text?
    m = TOOL_JSON_RE.search(s)
    if m:
        try:
            data = json.loads(m.group(1))
            return data.get("name"), data.get("arguments")
        except Exception:
            pass

    return None, None

def _repair_args_from_user(args: dict, user_msg: str) -> dict:
    """If the model left something as null, try to infer from the user message."""
    args = dict(args or {})
    if "order_id" in args and (args["order_id"] in (None, "", "null")):
        m = re.search(r"\b(\d{3,})\b", user_msg)
        if m:
            args["order_id"] = m.group(1)
    return args

# --- Agent runner ---
def run_agent(agent, user_msg: str) -> str:
    reply = agent(user_msg)

    # 1) prefer Strands message.content[*].text
    text = _reply_text(reply)

    # 2) try to parse tool call
    name, args = extract_tool_call(text)
    if name:
        args = _repair_args_from_user(args, user_msg)
        fn = TOOL_REGISTRY.get(name)
        if not fn:
            # Unknown tool name → just show the natural text (or a friendly reply)
            return f"(unknown tool '{name}') " + text
        try:
            return fn(**args)
        except Exception as e:
            return f"⚠️ Tool error: {e}"

    # 3) no tool call → just show the text
    return text

# --- Build agent ---
def build_agent(model_name: str):
    model = LiteLLMModel(
        provider="ollama",
        model=f"ollama/{model_name}",
        model_id=f"ollama/{model_name}",
        temperature=0.2,
        max_tokens=300,
        base_url="http://127.0.0.1:11434",
    )
    return Agent(
        model=model,
        tools=list(TOOL_REGISTRY.values()),
        system_prompt=(
            "You are a helpful support assistant. "
            "When users mention an order id (digits), use order tools. "
            "If they ask policy, use FAQ. If there's a problem, "
            "offer to create a support ticket. "
            "When you need a tool, respond ONLY with a single JSON object like "
            '{"name":"<tool>","arguments":{...}}. '
            "Otherwise, reply with natural language."
        ),
    )

# --- Streamlit UI ---
st.set_page_config(page_title="Strands Support Console (Local Ollama)", page_icon="🧵", layout="centered")
st.title("🧵 Strands Support Console — Local (Ollama)")
st.caption("Runs fully on local machine. Models must be pulled with Ollama first.")

model_choice = st.selectbox("Select local model (Ollama)", ["llama3", "llama3.1", "mistral"], index=0)
agent = build_agent(model_choice)

if "history" not in st.session_state:
    st.session_state.history = []

with st.form("chat", clear_on_submit=True):
    user_msg = st.text_input(
        "Ask anything (e.g., 'status for order 456', 'what's the return policy?', 'open a ticket for damaged item')",
        ""
    )
    submit = st.form_submit_button("Send")

if submit and user_msg.strip():
    final_reply = run_agent(agent, user_msg)
    st.session_state.history.append(("You", user_msg))
    st.session_state.history.append(("Agent", final_reply))

for role, text in st.session_state.history:
    st.markdown(f"**{'🧑' if role=='You' else '🧠'} {role}:** {text}")

st.divider()
st.subheader("Examples to try")
st.code(
    "status for order 456\n"
    "estimate delivery for 123\n"
    "what's your return policy?\n"
    "please open a ticket: package arrived damaged"
)
