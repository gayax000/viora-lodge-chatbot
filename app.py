"""
Viora Lodge Guest Assistant
---------------------------
A hybrid chatbot for a small hotel (Viora Lodge, Nuwara Eliya).

How it works (this is the part worth explaining in interviews/reports):
1. INTENT DETECTION - simple keyword matching decides what the guest is
   asking about (rooms, menu, check-in, attractions, location, general).
   This is more reliable than pure embedding similarity for precise facts
   like check-in times or menu items, where you can't afford an "almost
   right" answer.
2. STRUCTURED RETRIEVAL - based on the detected intent, we pull the exact
   relevant chunk of JSON data (not the whole knowledge base) - this is
   the "retrieval" half of RAG, just rule-based instead of embedding-based.
3. GENERATION - the retrieved chunk + the guest's question is sent to an
   LLM (Claude) with an instruction to answer ONLY using that context.
   This keeps answers grounded and prevents hallucination.
4. IMAGES - if the guest asks about a specific room, we also look up and
   display that room's photos directly, alongside the generated text.
5. MEMORY - the last few exchanges are kept and sent along with each new
   question, so guests can ask natural follow-ups like "what about the
   other one?" and have the bot understand what "the other one" refers to.
6. STREAMING - the answer is streamed into the chat bubble chunk by chunk
   as it's generated, instead of waiting for the full response.

To make this a "true" embedding-based RAG later, swap step 1 & 2 for:
  - chunk hotel_data.json into passages
  - embed each passage (e.g. sentence-transformers or an embeddings API)
  - embed the guest's question, retrieve top-k similar chunks via cosine
    similarity (e.g. using ChromaDB)
  That's a good "v2" to mention as future work in your report.
"""

import json
import os
import streamlit as st
from google import genai

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Viora Lodge Assistant", page_icon="🏔️")

with open("data/hotel_data.json", "r", encoding="utf-8") as f:
    DATA = json.load(f)

# The API key is read from an environment variable - never hardcode it in the
# source file. Set it before running: export GEMINI_API_KEY="your-key-here"
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

MODEL = "gemini-flash-lite-latest"  # more generous free-tier daily quota than gemini-flash-latest

# ---------------------------------------------------------------------------
# Step 1: Intent detection (keyword-based)
# ---------------------------------------------------------------------------

INTENT_KEYWORDS = {
    "rooms": ["room", "rooms", "bed", "beds", "sleep", "balcony", "photo", "picture", "pic", "queen", "triple"],
    "menu": ["menu", "food", "breakfast", "dinner", "eat", "meal", "curry", "vegetarian", "allergy", "beverage", "drink"],
    "delivery": ["delivery", "order", "pickme", "uber eats", "restaurant"],
    "checkin": ["check-in", "check in", "checkin", "check-out", "check out", "checkout", "arrival", "when can i"],
    "location": ["location", "address", "where", "directions", "train", "nanu oya", "colombo", "kandy", "map"],
    "attractions": ["attraction", "things to do", "visit", "explore", "gregory lake", "victoria park", "tea estate",
                     "hakgala", "moon plains", "horton plains", "world's end", "nearby", "around"],
    "weather": ["weather", "cold", "rain", "temperature", "climate", "what to pack", "clothes"],
    "reviews": ["review", "reviews", "guests say", "feedback", "rating"],
    "contact": ["contact", "whatsapp", "phone", "call", "book", "booking", "reserve", "reservation"],
}


def detect_intent(question: str) -> str:
    q = question.lower()
    scores = {intent: sum(1 for kw in kws if kw in q) for intent, kws in INTENT_KEYWORDS.items()}
    best_intent = max(scores, key=scores.get)
    return best_intent if scores[best_intent] > 0 else "general"


def detect_room(question: str):
    """If the question mentions a specific room, return that room's dict."""
    q = question.lower()
    for room in DATA["rooms"]:
        if room["id"] in q or any(word in q for word in room["name"].lower().split()):
            # crude but effective: match on room id ("triple"/"deluxe") or any
            # significant word from its name (e.g. "balcony", "queen")
            if room["id"] in q or "balcony" in q and room["id"] == "triple" or "queen" in q and room["id"] == "deluxe":
                return room
    return None


# ---------------------------------------------------------------------------
# Step 2: Structured retrieval - map intent -> relevant JSON slice
# ---------------------------------------------------------------------------

def retrieve_context(intent: str) -> dict:
    mapping = {
        "rooms": {"rooms": DATA["rooms"]},
        "menu": {"menu": DATA["menu"]},
        "delivery": {"food_delivery": DATA["food_delivery"]},
        "checkin": {
            "check_in": DATA["hotel"]["check_in"],
            "check_out": DATA["hotel"]["check_out"],
            "note": DATA["hotel"]["check_in_note"],
        },
        "location": {
            "location": DATA["hotel"]["location"],
            "getting_there": DATA["hotel"]["getting_there"],
        },
        "attractions": {"attractions": DATA["attractions"]},
        "weather": {"weather": DATA["hotel"]["weather"]},
        "reviews": {"reviews": DATA["reviews"]},
        "contact": {
            "whatsapp": DATA["hotel"]["whatsapp"],
            "whatsapp_link": DATA["hotel"]["whatsapp_link"],
        },
        "general": DATA["hotel"],
    }
    return mapping.get(intent, DATA["hotel"])


# ---------------------------------------------------------------------------
# Step 3: Generation - ask Claude to answer using ONLY the retrieved context
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are the guest assistant chatbot for Viora Lodge, a small
family-run lodge in Nuwara Eliya, Sri Lanka. Answer the guest's question in a
warm, concise, helpful tone using ONLY the context JSON provided below - do not
invent facts that are not in it. If the context does not contain the answer,
say you don't have that information and suggest contacting the lodge on
WhatsApp. Keep answers short (2-5 sentences) - this is a chat window, not an
essay."""


MAX_HISTORY_TURNS = 3  # how many past exchanges to remember (keeps token usage sane)


def generate_answer_stream(question: str, context: dict, history: list, placeholder, images: list):
    """Streams the answer into `placeholder` chunk by chunk, using `history`
    (previous turns) so the guest can ask follow-ups like 'what about the
    other one?' and have it understood. Returns the full final answer text."""
    user_message = f"Guest question: {question}\n\nContext:\n{json.dumps(context, indent=2)}"
    contents = history + [{"role": "user", "parts": [{"text": user_message}]}]

    stream = client.models.generate_content_stream(
        model=MODEL,
        contents=contents,
        config={
            "system_instruction": SYSTEM_PROMPT,
            "max_output_tokens": 800,
        },
    )

    accumulated = ""
    for chunk in stream:
        if chunk.text:
            accumulated += chunk.text
            render_bubble_into(placeholder, "assistant", accumulated, images=[])
    render_bubble_into(placeholder, "assistant", accumulated, images=images)  # add photos once streaming is done
    return accumulated


# ---------------------------------------------------------------------------
# Streamlit chat UI - custom two-sided bubbles (guest right, assistant left)
# ---------------------------------------------------------------------------

st.title("🏔️ Viora Lodge Assistant")
st.caption("Ask me about rooms, food, check-in times, or things to do nearby.")

st.markdown("""
<style>
.chat-row { display: flex; margin: 10px 0; }
.chat-row.user { justify-content: flex-end; }
.chat-row.assistant { justify-content: flex-start; }
.bubble {
    max-width: 70%;
    padding: 10px 16px;
    border-radius: 18px;
    line-height: 1.4;
    font-size: 15px;
}
.bubble.user {
    background-color: #2E7D5B;
    color: white;
    border-bottom-right-radius: 4px;
}
.bubble.assistant {
    background-color: #2B2F36;
    color: #E8E8E8;
    border-bottom-left-radius: 4px;
}
.bubble img { border-radius: 10px; margin-top: 8px; max-width: 100%; }
</style>
""", unsafe_allow_html=True)


def bubble_html(role: str, text: str, images=None) -> str:
    images = images or []
    imgs_html = "".join(f'<div><img src="{url}" width="260"></div>' for url in images)
    return f'<div class="chat-row {role}"><div class="bubble {role}">{text}{imgs_html}</div></div>'


def render_bubble(role: str, text: str, images=None):
    st.markdown(bubble_html(role, text, images), unsafe_allow_html=True)


def render_bubble_into(placeholder, role: str, text: str, images=None):
    placeholder.markdown(bubble_html(role, text, images), unsafe_allow_html=True)


if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Ayubowan! I'm the Viora Lodge guest assistant. Ask me anything about your stay.", "images": []}
    ]
if "gemini_history" not in st.session_state:
    st.session_state.gemini_history = []  # Gemini-format turns, used for memory of past exchanges

for msg in st.session_state.messages:
    render_bubble(msg["role"], msg["content"], msg.get("images", []))

question = st.chat_input("Ask about rooms, food, check-in, nearby places...")

if question:
    st.session_state.messages.append({"role": "user", "content": question, "images": []})
    render_bubble("user", question)

    intent = detect_intent(question)
    context = retrieve_context(intent)
    room = detect_room(question) if intent == "rooms" else None
    images = room["images"][:3] if room else []  # show up to 3 photos

    placeholder = st.empty()
    recent_history = st.session_state.gemini_history[-(MAX_HISTORY_TURNS * 2):]
    answer = generate_answer_stream(question, context, recent_history, placeholder, images)

    st.session_state.messages.append({"role": "assistant", "content": answer, "images": images})

    # remember this exchange for follow-up questions (store plain question, not the
    # full JSON context, to keep the history compact)
    st.session_state.gemini_history.append({"role": "user", "parts": [{"text": question}]})
    st.session_state.gemini_history.append({"role": "model", "parts": [{"text": answer}]})
