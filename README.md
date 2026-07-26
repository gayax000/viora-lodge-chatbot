# Viora Lodge Guest Assistant

A guest-facing chatbot for **Viora Lodge**, a small family-run lodge in Nuwara
Eliya, Sri Lanka. Guests can ask about rooms (with photos), the daily
breakfast/dinner offering, check-in/check-out times, directions, and nearby
attractions - all through a simple chat interface.

Built as a learning project to practice retrieval-grounded chatbot design
(hybrid RAG) using a real small business as the case study.

## How it works

1. **Intent detection** - keyword matching classifies the guest's question
   (rooms / menu / check-in / location / attractions / weather / reviews /
   contact / general).
2. **Structured retrieval** - based on the intent, the exact relevant slice
   of `data/hotel_data.json` is pulled - not the whole knowledge base. This
   avoids the "confidently wrong price" problem that pure embedding search
   can have with precise facts.
3. **Generation** - the retrieved context + the guest's question is sent to
   Gemini (Google's LLM) with an instruction to answer *only* from that
   context, keeping answers grounded instead of hallucinated.
4. **Images** - if a guest asks about a specific room, its real photos (from
   the lodge's own website) are shown alongside the text answer.

This is a **hybrid RAG** approach: rule-based retrieval instead of embedding
similarity search, since the knowledge base is small and mostly exact facts
(check-in times, menu items) rather than long free-form documents.

### Possible v2 (embedding-based RAG)

To extend this into a "true" RAG system:
- Chunk `hotel_data.json` into text passages
- Embed each passage (e.g. `sentence-transformers` or an embeddings API)
- Store embeddings in a local vector DB (e.g. ChromaDB)
- Embed the guest's question and retrieve the top-k most similar chunks by
  cosine similarity, instead of keyword-based intent detection

Worth mentioning as future work in a report or interview.

## Setup

```bash
pip install -r requirements.txt
```

Get a free API key from [Google AI Studio](https://aistudio.google.com) (no
credit card needed), then set it as an environment variable:

```bash
export GEMINI_API_KEY="your-key-here"
```

Never commit this key to GitHub or paste it anywhere public - if a key is
ever exposed, delete it in AI Studio and generate a new one.

Run locally:

```bash
streamlit run app.py
```

## Data source

Hotel information (rooms, menu, attractions, reviews, check-in times) was
gathered from Viora Lodge's own public website. Data lives in
`data/hotel_data.json` - update it directly if details change.

## Guest access ideas (for the "real world" pitch)

- **QR code** printed at reception / in rooms, linking to the hosted chatbot
  (simplest, no app needed for guests)
- **Website chat widget** embedded on the lodge's existing site
- **WhatsApp integration** (stretch goal) - since the lodge already takes
  bookings over WhatsApp, this would be a natural extension using the
  WhatsApp Business API

## Project structure

```
viora-lodge-chatbot/
├── app.py                 # Streamlit app: intent detection, retrieval, chat UI
├── data/
│   └── hotel_data.json    # Knowledge base: rooms, menu, attractions, etc.
├── requirements.txt
└── README.md
```
