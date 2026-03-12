"""
src/server.py
─────────────
FastAPI application that:
  • Serves the static frontend at GET /
  • Accepts WebSocket connections at /ws and hands them off to the Pipecat bot
  • Initialises the RAG vector store exactly once on startup
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.rag import init_rag
from src.bot import run_bot

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent.parent / "static"


# ── Lifespan: warm up RAG store before accepting traffic ─────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initialising RAG vector store …")
    init_rag()
    logger.info("RAG vector store initialised ✓")
    yield
    logger.info("Server shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Voice-to-Voice RAG Assistant",
    description="Real-time voice assistant powered by Pipecat, Deepgram, ElevenLabs, and LangChain.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def index():
    """Serve the browser client."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health")
async def health():
    """Simple health-check endpoint."""
    return {"status": "ok"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    Accept a WebSocket connection and hand it off to the Pipecat voice pipeline.
    Each connection runs an independent bot instance in its own async task.
    """
    await websocket.accept()
    client_host = websocket.client.host if websocket.client else "unknown"
    logger.info("WebSocket connected: %s", client_host)

    try:
        await run_bot(websocket)
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected cleanly: %s", client_host)
    except Exception as exc:  # noqa: BLE001
        logger.exception("WebSocket error (%s): %s", client_host, exc)
        try:
            await websocket.close(code=1011, reason="Internal server error")
        except Exception:  # noqa: BLE001
            pass


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.server:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8000)),
        reload=True,
        reload_excludes=["*.venv*", ".venv", "*.pyc", "__pycache__"],
        log_level="info",
    )
