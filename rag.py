"""
Embedding-based retrieval for the Viora Lodge Assistant (v2 - true RAG).

Replaces the old keyword intent-detection + manual JSON-slice retrieval with:
  1. CHUNKING - hotel_data.json is broken into short, self-contained text
     passages (one per room, one per attraction, one for the menu, etc).
  2. EMBEDDING - each chunk is converted into a vector using Gemini's
     embedding model (gemini-embedding-001), so passages with similar
     *meaning* end up with similar vectors - not just matching keywords.
  3. RETRIEVAL - the guest's question is embedded the same way, and we
     retrieve the top-k chunks whose vectors are most similar (cosine
     similarity) - this works even if the guest's wording doesn't share
     any exact keywords with the knowledge base.

Embeddings are computed once per app run and cached (st.cache_resource),
since re-embedding the same small knowledge base on every question would
waste API calls and add latency for no benefit.
"""

import json
import math

import streamlit as st
from google import genai
from google.genai import types

EMBED_MODEL = "gemini-embedding-001"


# ---------------------------------------------------------------------------
# Step 1: Chunking - turn the JSON knowledge base into short text passages
# ---------------------------------------------------------------------------

def build_chunks(data: dict) -> list:
    """Returns a list of {"text": ..., "room_id": ... or None} chunks.
    room_id is set only for chunks that describe a specific room, so we can
    look up that room's photos when it's the top retrieved match."""
    chunks = []
    hotel = data["hotel"]

    chunks.append({
        "text": (
            f"Viora Lodge is located at {hotel['location']}, at {hotel['elevation']}. "
            f"{hotel['at_a_glance']}. Getting there by train: {hotel['getting_there']['by_train']} "
            f"By road: {hotel['getting_there']['by_road']}"
        ),
        "room_id": None,
    })

    chunks.append({
        "text": (
            f"Check-in at Viora Lodge is {hotel['check_in']}. Check-out is {hotel['check_out']}. "
            f"{hotel['check_in_note']}"
        ),
        "room_id": None,
    })

    chunks.append({"text": f"Weather in Nuwara Eliya at Viora Lodge: {hotel['weather']}", "room_id": None})

    chunks.append({
        "text": f"Contact Viora Lodge on WhatsApp at {hotel['whatsapp']} ({hotel['whatsapp_link']}) to ask questions or make a booking.",
        "room_id": None,
    })

    for room in data["rooms"]:
        chunks.append({
            "text": (
                f"{room['name']}: {room['description']} Features: {', '.join(room['features'])}. "
                f"Sleeps up to {room['sleeps']} guests."
            ),
            "room_id": room["id"],
        })

    menu = data["menu"]
    breakfast = "; ".join(f"{i['item']} served with {i['served_with']}" if i["served_with"] else i["item"] for i in menu["breakfast"])
    dinner = "; ".join(f"{i['item']} served with {i['served_with']}" if i["served_with"] else i["item"] for i in menu["dinner"])
    chunks.append({
        "text": (
            f"Viora Lodge menu. {menu['note']} Breakfast options: {breakfast}. "
            f"Dinner options: {dinner}. Beverages: {', '.join(menu['beverages'])}. {menu['extras']}"
        ),
        "room_id": None,
    })

    delivery = data["food_delivery"]
    apps = "; ".join(f"{a['name']} - {a['note']}" for a in delivery["apps"])
    restaurants = "; ".join(f"{r['name']} - {r['note']}" for r in delivery["nearby_restaurants"])
    chunks.append({
        "text": f"Food delivery near Viora Lodge. Delivery apps: {apps}. Nearby restaurants: {restaurants}",
        "room_id": None,
    })

    for attraction in data["attractions"]:
        chunks.append({
            "text": f"{attraction['name']} ({attraction['type']}) near Viora Lodge: {attraction['description']}",
            "room_id": None,
        })

    reviews_text = " ".join(f'"{r["text"]}" ({r["context"]})' for r in data["reviews"])
    chunks.append({"text": f"Guest reviews of Viora Lodge: {reviews_text}", "room_id": None})

    return chunks


# ---------------------------------------------------------------------------
# Step 2: Embedding - compute a vector per chunk, cached for the app's lifetime
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Indexing knowledge base...")
def build_index(_client: genai.Client, data_json: str) -> list:
    """Embeds every chunk once and caches the result. `data_json` (a string)
    is passed only so Streamlit's cache knows to rebuild if hotel_data.json
    ever changes - the actual dict is re-parsed from it here."""
    data = json.loads(data_json)
    chunks = build_chunks(data)

    texts = [c["text"] for c in chunks]
    result = _client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
    )
    for chunk, embedding in zip(chunks, result.embeddings):
        chunk["vector"] = embedding.values
    return chunks


# ---------------------------------------------------------------------------
# Step 3: Retrieval - embed the question, rank chunks by cosine similarity
# ---------------------------------------------------------------------------

def cosine_similarity(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def retrieve(client: genai.Client, question: str, index: list, top_k: int = 4) -> list:
    """Returns the top_k chunks most semantically similar to `question`."""
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=question,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    query_vector = result.embeddings[0].values

    scored = [(cosine_similarity(query_vector, c["vector"]), c) for c in index]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [c for _, c in scored[:top_k]]
