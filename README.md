# Voice-to-Voice RAG Assistant

Real-time voice assistant powered by **Pipecat**, **Deepgram STT**, **ElevenLabs TTS**, **LangChain + FAISS RAG**, and **Langfuse** observability.

---

## Architecture

```
Browser mic → WebSocket → FastAPI(/ws)
  → Pipecat pipeline
      → Deepgram STT (speech → text)
      → RAGProcessor (inject FAISS context)
      → OpenAI GPT-4o-mini (generate answer)
      → ElevenLabs TTS (text → speech)
  → WebSocket → Browser speaker
```

---

## Quick Start

### 1. Install Dependencies

```bash
cd "Voice ass"
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.template .env
# Open .env and fill in all API keys:
#   DEEPGRAM_API_KEY, ELEVENLABS_API_KEY, ELEVENLABS_VOICE_ID
#   OPENAI_API_KEY
#   LANGFUSE_SECRET_KEY, LANGFUSE_PUBLIC_KEY
```

### 3. Run the Server

```bash
python -m uvicorn src.server:app --reload --host 0.0.0.0 --port 8000
```

### 4. Open the App

Navigate to **http://localhost:8000** in Chrome or Firefox and click **Start Listening**.

---

## Project Structure

```
Voice ass/
├── .env.template          # API key template
├── requirements.txt       # Python dependencies
├── docs/
│   └── employee_handbook.txt   # RAG knowledge base
├── src/
│   ├── rag.py             # LangChain + FAISS RAG pipeline
│   ├── bot.py             # Pipecat voice pipeline
│   └── server.py          # FastAPI + WebSocket server
└── static/
    └── index.html         # Browser mic/speaker client
```

---

## Module Reference

| File | Purpose |
|---|---|
| `src/rag.py` | Loads handbook, builds FAISS vector store, runs LangChain LCEL chain, traces via Langfuse callback |
| `src/bot.py` | Pipecat pipeline: transport → STT → VAD → RAGProcessor → LLM → TTS |
| `src/server.py` | FastAPI app, `/ws` WebSocket endpoint, static file serving |
| `static/index.html` | Single-file browser client; mic capture + PCM audio playback |

---

## Observability

All LLM calls are traced in **Langfuse**. Visit your [Langfuse dashboard](https://cloud.langfuse.com) to inspect:
- Per-query latency
- Token usage and cost
- Retrieval context

---

## Tips

- **Sample rate**: the frontend sends 16 kHz mono PCM; Deepgram is configured to match.
- **Replace the knowledge base**: swap `docs/employee_handbook.txt` with any plain-text document and restart the server.
- **Change the voice**: set `ELEVENLABS_VOICE_ID` in `.env` to any ElevenLabs voice ID.
- **Keyboard shortcut**: press **Space** (when the browser tab is focused) to toggle the session.
