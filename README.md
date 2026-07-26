# Viora Lodge Guest Assistant

A guest-facing chatbot for **Viora Lodge**, a small family-run lodge in Nuwara
Eliya, Sri Lanka. Guests can ask about rooms (with photos), the daily
breakfast/dinner offering, check-in/check-out times, directions, and nearby
attractions - all through a simple chat interface.

Built as a learning project to practice retrieval-grounded chatbot design
(true embedding-based RAG) using a real small business as the case study.

## How it works

1. **Chunking + embedding** (`rag.py`) - the knowledge base
   (`data/hotel_data.json`) is split into short, self-contained text passages
   (one per room, one per attraction, one for the menu, etc.), and each is
   embedded into a vector using Gemini's embedding model
   (`gemini-embedding-001`). Embeddings are computed once per app run and
   cached, since the knowledge base doesn't change between questions.
2. **Retrieval** - the guest's question is embedded the same way, and the
   top-k most semantically similar passages are retrieved by cosine
   similarity. This works even when the guest's wording doesn't share exact
   keywords with the knowledge base - e.g. "where can I grab food nearby"
   still finds the menu/delivery passages without ever matching the word
   "menu."
3. **Generation** - the retrieved passages + the guest's question are sent
   to Gemini with an instruction to answer *only* from that context,
   keeping answers grounded instead of hallucinated.
4. **Images** - if one of the top retrieved passages describes a specific
   room, that room's real photos (from the lodge's own website) are shown
   alongside the text answer.
5. **Memory** - the last few exchanges are kept and sent with each new
   question, so guests can ask natural follow-ups ("what about the other
   one?") and have them understood.
6. **Streaming** - answers are streamed into the chat bubble as they
   generate, instead of appearing all at once.

### Earlier version (v1)

The first version used keyword matching to classify intent (rooms / menu /
check-in / etc.) and pulled a matching slice of the JSON as context - a
"hybrid RAG" approach. It worked, but was brittle to guest phrasing that
didn't share exact keywords with the knowledge base. This version replaces
that with real vector search.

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

## Multi-language support

A sidebar toggle lets guests pick **English, Sinhala, or Tamil**. The
knowledge base itself stays in English (much easier to maintain as one
source of truth), and the model is instructed to respond in whichever
language is selected - it translates on the fly rather than needing a
separate knowledge base per language.

> **Note:** the Sinhala/Tamil interface strings (greeting, captions) were
> machine-translated for this demo. Before any real guest-facing use, have
> a native speaker review them for accuracy and tone.

## Booking capture

A sidebar form ("📅 Request a Booking") lets guests enter their name, room
preference, dates, and party size. Submitting generates a pre-filled
WhatsApp link - tapping it opens WhatsApp with the full request ready to
send straight to the lodge's real number. This matches how Viora Lodge
already takes bookings today, so no separate database or backend is needed.

## Guest access ideas (for the "real world" pitch)

- **QR code** printed at reception / in rooms, linking to the hosted chatbot
  (simplest, no app needed for guests)
- **Website chat widget** embedded on the lodge's existing site
- **Full WhatsApp Business API integration** (stretch goal) - the current
  booking form hands off to WhatsApp via a simple link; a fuller integration
  would let guests chat with the bot directly inside WhatsApp itself

## Project structure

```
viora-lodge-chatbot/
├── app.py                 # Streamlit app: chat UI, streaming, memory
├── rag.py                 # Chunking, embedding, and cosine-similarity retrieval
├── data/
│   └── hotel_data.json    # Knowledge base: rooms, menu, attractions, etc.
├── requirements.txt
└── README.md
```
