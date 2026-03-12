"""
src/bot.py
──────────
Direct async voice pipeline using raw websockets for Deepgram STT.
FastAPI passes the WebSocket in; we handle everything inline:
  - Stream PCM audio from browser → Deepgram Streaming STT (raw websockets API)
  - On final transcript → RAG → OpenAI → ElevenLabs TTS
  - Stream OpenAI TTS MP3 audio back through the same FastAPI WebSocket

Uses OpenAI TTS (tts-1) for speech synthesis.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from urllib.parse import urlencode

from dotenv import load_dotenv
from fastapi import WebSocket, WebSocketDisconnect
import websockets as ws_lib
from openai import AsyncOpenAI

from src.rag import retrieve_context

load_dotenv()
logger = logging.getLogger(__name__)

RAG_TIMEOUT = 15
DG_URL = "wss://api.deepgram.com/v1/listen"
DG_PARAMS = urlencode({
    "model": "nova-2",
    "language": "en-US",
    "punctuate": "true",
    "encoding": "linear16",
    "sample_rate": "16000",
    "channels": "1",
    "smart_format": "true",
    "interim_results": "false",
})


async def run_bot(websocket: WebSocket) -> None:
    """
    Run the full voice pipeline for one WebSocket session.
    Audio in (PCM 16kHz mono) → STT → RAG → LLM → TTS → audio out (MP3).
    """
    session_id = id(websocket)
    logger.info("[bot] Session %s started", session_id)

    oai_client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    tts_voice = os.getenv("OPENAI_TTS_VOICE", "alloy")  # alloy | echo | fable | onyx | nova | shimmer

    transcript_queue: asyncio.Queue[str] = asyncio.Queue()

    # ── TTS helper (OpenAI tts-1) ────────────────────────────────────────────
    async def speak(text: str) -> None:
        logger.info("[TTS] Speaking: %r", text[:80])
        await websocket.send_text(json.dumps({"type": "tts_start"}))
        try:
            async with oai_client.audio.speech.with_streaming_response.create(
                model="tts-1",
                voice=tts_voice,
                input=text,
                response_format="mp3",
            ) as response:
                async for chunk in response.iter_bytes(chunk_size=4096):
                    if chunk:
                        await websocket.send_bytes(chunk)
        except Exception as exc:
            logger.exception("[TTS] Error: %s", exc)
        await websocket.send_text(json.dumps({"type": "tts_end"}))

    # ── RAG + LLM helper ─────────────────────────────────────────────────────
    async def answer(query: str) -> str:
        await websocket.send_text(json.dumps({"type": "transcript", "text": query}))

        try:
            context = await asyncio.wait_for(retrieve_context(query), timeout=RAG_TIMEOUT)
        except asyncio.TimeoutError:
            logger.warning("[RAG] Timed out")
            context = ""
        except Exception as exc:
            logger.exception("[RAG] Error: %s", exc)
            context = ""

        system_msg = (
            "You are a helpful HR voice assistant for Scraper. "
            "Answer ONLY using the context below. If not found, say you don't know. "
            "Keep answers to 2-4 sentences, no markdown or bullet points.\n\n"
            f"Context:\n{context}"
        ) if context else (
            "You are a helpful HR voice assistant. "
            "Keep answers to 2-4 sentences, no markdown or bullet points."
        )

        response = await oai_client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": query},
            ],
        )
        reply = response.choices[0].message.content.strip()
        await websocket.send_text(json.dumps({"type": "response", "text": reply}))
        logger.info("[LLM] Reply: %r", reply[:100])
        return reply

    # ── Transcript consumer ──────────────────────────────────────────────────
    async def process_transcripts():
        while True:
            try:
                query = await asyncio.wait_for(transcript_queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            try:
                reply = await answer(query)
                await speak(reply)
            except WebSocketDisconnect:
                break
            except Exception as exc:
                logger.exception("[bot] Error processing transcript: %s", exc)

    # ── Deepgram receiver: reads STT results → puts into queue ───────────────
    async def deepgram_receiver(dg_ws):
        try:
            async for message in dg_ws:
                try:
                    data = json.loads(message)
                    # Only process final results (not interim)
                    if data.get("type") == "Results" and data.get("is_final"):
                        alts = data.get("channel", {}).get("alternatives", [])
                        if alts:
                            transcript = alts[0].get("transcript", "").strip()
                            if transcript:
                                logger.info("[STT] Final: %r", transcript)
                                await transcript_queue.put(transcript)
                except json.JSONDecodeError:
                    pass
        except Exception as exc:
            logger.warning("[STT] Deepgram receiver ended: %s", exc)

    # ── Main audio loop: browser → Deepgram ─────────────────────────────────
    async def receive_audio():
        dg_headers = {"Authorization": f"Token {os.environ['DEEPGRAM_API_KEY']}"}
        url = f"{DG_URL}?{DG_PARAMS}"

        try:
            async with ws_lib.connect(url, additional_headers=dg_headers) as dg_ws:
                logger.info("[STT] Connected to Deepgram ✓")

                # Start listening for Deepgram results in background
                dg_task = asyncio.create_task(deepgram_receiver(dg_ws))

                try:
                    while True:
                        data = await websocket.receive()
                        if data["type"] == "websocket.disconnect":
                            break
                        if "bytes" in data and data["bytes"]:
                            await dg_ws.send(data["bytes"])
                except WebSocketDisconnect:
                    pass
                except Exception as exc:
                    logger.exception("[bot] Audio receive error: %s", exc)
                finally:
                    # Close Deepgram with CloseStream
                    try:
                        await dg_ws.send(json.dumps({"type": "CloseStream"}))
                        await asyncio.sleep(0.3)
                    except Exception:
                        pass
                    dg_task.cancel()
                    try:
                        await dg_task
                    except asyncio.CancelledError:
                        pass

        except asyncio.TimeoutError:
            logger.error("[STT] Deepgram connection timed out")
            await websocket.send_text(json.dumps({"type": "error", "message": "Speech service timed out."}))
        except Exception as exc:
            logger.exception("[STT] Deepgram connection error: %s", exc)
            try:
                await websocket.send_text(json.dumps({"type": "error", "message": "Speech service unavailable."}))
            except Exception:
                pass

    # ── Entry point ───────────────────────────────────────────────────────────
    try:
        # Send greeting
        greeting = "Hello! I'm your Scraper HR assistant. How can I help you today?"
        await websocket.send_text(json.dumps({"type": "response", "text": greeting}))
        await speak(greeting)

        consumer_task = asyncio.create_task(process_transcripts())
        await receive_audio()

        consumer_task.cancel()
        try:
            await consumer_task
        except asyncio.CancelledError:
            pass

    except WebSocketDisconnect:
        logger.info("[bot] Session %s disconnected", session_id)
    except Exception as exc:
        logger.exception("[bot] Unhandled error (session %s): %s", session_id, exc)
    finally:
        logger.info("[bot] Session %s ended", session_id)
