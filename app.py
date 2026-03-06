"""
LLM Model Hub — FastAPI backend
Run on the model server (10.10.0.218):
    pip install -r requirements.txt
    uvicorn app:app --host 0.0.0.0 --port 5000
"""

import os
import signal
import socket
import subprocess
from contextlib import asynccontextmanager
from typing import Dict, List

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── Model registry ────────────────────────────────────────────────────────────

MODEL_CONFIGS: Dict[str, dict] = {
    "mistral": {
        "name": "Mistral-7B-Instruct-v0.3",
        "description": "General-purpose chat & instruction following (Q8_0, 8 K ctx)",
        "type": "chat",
        "port": 8081,
        "command": [
            "llama-server",
            "-m", "/data/models/ttt/Mistral-7B-Instruct-v0.3-Q8_0.gguf",
            "--port", "8081",
            "--host", "0.0.0.0",
            "--ctx-size", "8192",
            "--temp", "0.7",
            "--top-p", "0.9",
            "--repeat-penalty", "1.1",
            "-ngl", "99",
        ],
    },
    "whisper": {
        "name": "Whisper Large v3",
        "description": "Speech-to-text transcription — up to 30 s audio per request",
        "type": "stt",
        "port": 8082,
        "command": [
            "whisper-server",
            "-m", "/data/models/stt/ggml-large-v3.bin",
            "--host", "0.0.0.0",
            "--port", "8082",
        ],
    },
    "qwen3tts": {
        "name": "Qwen3 TTS",
        "description": "Zero-shot text-to-speech synthesis — max 8 000 tokens",
        "type": "tts",
        "port": 8083,
        "command": [
            "/data/models/tts/env_tts_qwen/bin/python",
            "/data/models/tts/qwen_api.py",
        ],
    },
}

# Processes started (and managed) by this server
_processes: Dict[str, subprocess.Popen] = {}

# Default reference text bundled with the Whisper harvard.wav sample
_DEFAULT_REF_TEXT = (
    "The stale smell of old beer lingers. It takes heat to bring out the odor. "
    "A cold dip restores health and zest. A salt pickle tastes fine with ham. "
    "Tacos al pastor are my favorite. A zestful food is the hot cross bun."
)


# ── Lifespan: clean up managed processes on shutdown ──────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    for proc in _processes.values():
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()


app = FastAPI(title="LLM Model Hub", version="1.0.0", lifespan=lifespan)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _port_open(port: int) -> bool:
    """Return True if something is already listening on the port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        try:
            s.connect(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _require_running(model_id: str) -> None:
    cfg = MODEL_CONFIGS[model_id]
    if not _port_open(cfg["port"]):
        raise HTTPException(
            status_code=503,
            detail=(
                f"{cfg['name']} is not running on port {cfg['port']}. "
                f"Start it via the UI or POST /api/start/{model_id}."
            ),
        )


# ── Model metadata & status ───────────────────────────────────────────────────

@app.get("/api/models")
async def list_models():
    """Return model metadata (strips internal 'command' field)."""
    return {
        mid: {k: v for k, v in cfg.items() if k != "command"}
        for mid, cfg in MODEL_CONFIGS.items()
    }


@app.get("/api/status")
async def get_status():
    """Return running / managed state for every model."""
    return {
        mid: {
            "running": _port_open(cfg["port"]),
            "managed": mid in _processes and _processes[mid].poll() is None,
        }
        for mid, cfg in MODEL_CONFIGS.items()
    }


# ── Model lifecycle ───────────────────────────────────────────────────────────

@app.post("/api/start/{model_id}")
async def start_model(model_id: str):
    if model_id not in MODEL_CONFIGS:
        raise HTTPException(status_code=404, detail="Unknown model id.")
    cfg = MODEL_CONFIGS[model_id]

    if _port_open(cfg["port"]):
        return {"status": "already_running", "model": model_id}
    if model_id in _processes and _processes[model_id].poll() is None:
        return {"status": "already_starting", "model": model_id}

    try:
        proc = subprocess.Popen(
            cfg["command"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,  # own process group for clean kill
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=500, detail=f"Executable not found: {exc}"
        ) from exc

    _processes[model_id] = proc
    return {"status": "starting", "model": model_id, "pid": proc.pid}


@app.post("/api/stop/{model_id}")
async def stop_model(model_id: str):
    if model_id not in MODEL_CONFIGS:
        raise HTTPException(status_code=404, detail="Unknown model id.")

    proc = _processes.get(model_id)
    if proc is None or proc.poll() is not None:
        return {"status": "not_managed", "model": model_id}

    try:
        # Kill the entire process group so child threads/processes also die
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    except OSError:
        proc.terminate()

    _processes.pop(model_id, None)
    return {"status": "stopped", "model": model_id}


# ── Mistral chat (OpenAI-compatible) ─────────────────────────────────────────

class Msg(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[Msg]
    max_tokens: int = 500


@app.post("/api/chat")
async def chat(req: ChatRequest):
    _require_running("mistral")
    port = MODEL_CONFIGS["mistral"]["port"]

    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            r = await client.post(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json={
                    "model": "Mistral-7B-Instruct-v0.3-Q8_0.gguf",
                    "messages": [m.model_dump() for m in req.messages],
                    "max_tokens": req.max_tokens,
                },
            )
            r.raise_for_status()
            return r.json()
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=exc.response.status_code, detail=exc.response.text
            ) from exc
        except httpx.RequestError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc


# ── Whisper STT ───────────────────────────────────────────────────────────────

@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...)):
    _require_running("whisper")
    port = MODEL_CONFIGS["whisper"]["port"]
    data = await file.read()

    async with httpx.AsyncClient(timeout=180.0) as client:
        try:
            r = await client.post(
                f"http://127.0.0.1:{port}/inference",
                files={"file": (file.filename, data, file.content_type or "audio/wav")},
                data={"model": "whisper-1"},
            )
            r.raise_for_status()
            return r.json()
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=exc.response.status_code, detail=exc.response.text
            ) from exc
        except httpx.RequestError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc


# ── Qwen3 TTS ─────────────────────────────────────────────────────────────────

@app.post("/api/tts")
async def text_to_speech(
    text: str = Form(...),
    language: str = Form("English"),
    ref_text: str = Form(_DEFAULT_REF_TEXT),
    ref_audio: UploadFile = File(...),
):
    _require_running("qwen3tts")
    port = MODEL_CONFIGS["qwen3tts"]["port"]
    audio_bytes = await ref_audio.read()

    async with httpx.AsyncClient(timeout=300.0) as client:
        try:
            r = await client.post(
                f"http://127.0.0.1:{port}/tts/non-streaming",
                files={
                    "ref_audio": (
                        ref_audio.filename,
                        audio_bytes,
                        ref_audio.content_type or "audio/wav",
                    )
                },
                data={"text": text, "language": language, "ref_text": ref_text},
            )
            r.raise_for_status()
            return StreamingResponse(
                iter([r.content]),
                media_type="audio/wav",
                headers={"Content-Disposition": 'attachment; filename="output.wav"'},
            )
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=exc.response.status_code, detail=exc.response.text
            ) from exc
        except httpx.RequestError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc


# ── Serve the SPA last (catch-all) ────────────────────────────────────────────

app.mount("/", StaticFiles(directory="static", html=True), name="static")
