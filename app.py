"""
Viora Lodge Guest Assistant
---------------------------
A RAG-powered chatbot for a small hotel (Viora Lodge, Nuwara Eliya).

How it works (this is the part worth explaining in interviews/reports):
1. CHUNKING + EMBEDDING - the knowledge base (data/hotel_data.json) is split
   into short passages (rooms, menu, attractions, policies, etc.) and each
   one is embedded into a vector using Gemini's embedding model. See rag.py.
2. RETRIEVAL - the guest's question is embedded the same way, and the top-k
   most semantically similar passages are retrieved by cosine similarity -
   this works even when the guest's wording doesn't share exact keywords
   with the knowledge base (e.g. "where can I get food nearby" still finds
   the menu/delivery passages).
3. GENERATION - the retrieved passages + the guest's question are sent to
   Gemini with an instruction to answer ONLY from that context, keeping
   answers grounded and preventing hallucination.
4. IMAGES - if one of the top retrieved passages describes a specific room,
   that room's photos are shown alongside the generated text.
5. MEMORY - the last few exchanges are kept and sent along with each new
   question, so guests can ask natural follow-ups like "what about the
   other one?" and have the bot understand what "the other one" refers to.
6. STREAMING - the answer is streamed into the chat bubble chunk by chunk
   as it's generated, instead of waiting for the full response.
"""

import json
import os
import streamlit as st
from google import genai

import rag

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

# Build (or load from cache) the embedding index once per app run.
with open("data/hotel_data.json", "r", encoding="utf-8") as f:
    _raw_json = f.read()
RAG_INDEX = rag.build_index(client, _raw_json)


def detect_room_from_chunks(chunks: list):
    """If any of the retrieved chunks describes a specific room, return that
    room's full dict (for photos) - looked up by the room_id tagged in rag.py."""
    for chunk in chunks:
        if chunk["room_id"]:
            return next((r for r in DATA["rooms"] if r["id"] == chunk["room_id"]), None)
    return None


# ---------------------------------------------------------------------------
# Step 3: Generation - ask Claude to answer using ONLY the retrieved context
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are the guest assistant chatbot for Viora Lodge, a small
family-run lodge in Nuwara Eliya, Sri Lanka. Answer the guest's question in a
warm, concise, helpful tone using ONLY the retrieved knowledge base passages
provided below - do not invent facts that are not in them. If the passages
don't contain the answer, say you don't have that information and suggest
contacting the lodge on WhatsApp. Keep answers short (2-5 sentences) - this
is a chat window, not an essay."""


MAX_HISTORY_TURNS = 3  # how many past exchanges to remember (keeps token usage sane)


def generate_answer_stream(question: str, retrieved_chunks: list, history: list, placeholder, images: list):
    """Streams the answer into `placeholder` chunk by chunk, using `history`
    (previous turns) so the guest can ask follow-ups like 'what about the
    other one?' and have it understood. Returns the full final answer text."""
    passages = "\n\n".join(f"- {c['text']}" for c in retrieved_chunks)
    user_message = f"Guest question: {question}\n\nRelevant knowledge base passages:\n{passages}"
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

    retrieved_chunks = rag.retrieve(client, question, RAG_INDEX, top_k=4)
    room = detect_room_from_chunks(retrieved_chunks)
    images = room["images"][:3] if room else []  # show up to 3 photos

    placeholder = st.empty()
    recent_history = st.session_state.gemini_history[-(MAX_HISTORY_TURNS * 2):]
    answer = generate_answer_stream(question, retrieved_chunks, recent_history, placeholder, images)

    st.session_state.messages.append({"role": "assistant", "content": answer, "images": images})

    # remember this exchange for follow-up questions (store plain question, not the
    # full JSON context, to keep the history compact)
    st.session_state.gemini_history.append({"role": "user", "parts": [{"text": question}]})
    st.session_state.gemini_history.append({"role": "model", "parts": [{"text": answer}]})
