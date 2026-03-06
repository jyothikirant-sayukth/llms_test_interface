# LLM Model Hub

A self-hosted web interface for managing and interacting with multiple local AI models — chat, speech-to-text, and text-to-speech — from a single browser tab.

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Using the Interface](#using-the-interface)
   - [Starting / Stopping a Model](#starting--stopping-a-model)
   - [Chat (Mistral)](#chat-mistral)
   - [Speech-to-Text (Whisper)](#speech-to-text-whisper)
   - [Text-to-Speech (Qwen3 TTS)](#text-to-speech-qwen3-tts)
3. [Implementation](#implementation)
   - [Architecture](#architecture)
   - [Backend (app.py)](#backend-apppy)
   - [API Reference](#api-reference)
   - [Frontend (static/index.html)](#frontend-staticindexhtml)
   - [Model Configurations](#model-configurations)

---

## Quick Start

Run the following on the model server (`10.10.0.218`):

```bash
cd /tmp/llms
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 5000
```

Then open your browser and navigate to:

```
http://10.10.0.218:5000
```

That's it. No further configuration is required.

---

## Using the Interface

### Starting / Stopping a Model

The **sidebar** on the left lists all three models. Each card shows a status indicator:

| Colour | Meaning |
|--------|---------|
| 🔴 Red | Model is not running |
| 🟡 Yellow (pulsing) | Model is starting up |
| 🟢 Green | Model is ready |

1. Click a model card to select it.
2. The **Start** button appears in the top bar when the model is not running — click it to launch the model process automatically.
3. Click **Stop** to gracefully terminate a model you started from the UI.

> Models that were already running before the Hub was launched are detected automatically (the dot turns green) but cannot be stopped from the UI — they are not managed processes.

---

### Chat (Mistral)

Select **Mistral-7B-Instruct-v0.3** from the sidebar.

1. Start the model if the dot is red.
2. Type a message in the input box at the bottom.
3. Press **Enter** to send (or **Shift+Enter** for a new line).
4. The assistant reply streams back and the full conversation history is kept for multi-turn context.

**Options available in the chat footer:**

| Option | Default | Description |
|--------|---------|-------------|
| Max tokens slider | 500 | Maximum number of tokens the model will generate per reply |
| Clear chat button | — | Wipes the conversation history |

---

### Speech-to-Text (Whisper)

Select **Whisper Large v3** from the sidebar.

1. Start the model if the dot is red.
2. Drag and drop an audio file onto the upload zone, or click it to browse.
   - Supported formats: WAV, MP3, M4A, OGG
   - Maximum audio length: ~30 seconds per request
3. Click **Transcribe**.
4. The transcript appears in the result box below and can be copied freely.

---

### Text-to-Speech (Qwen3 TTS)

Select **Qwen3 TTS** from the sidebar.

1. Start the model if the dot is red.
2. Fill in the form:

| Field | Required | Description |
|-------|----------|-------------|
| Text to synthesize | ✅ | The text you want converted to speech |
| Language | ✅ | Language of the target text (default: English) |
| Reference audio | ✅ | A short WAV/MP3 clip of the voice you want to clone |
| Reference text | ✅ | Exact transcript of the reference audio (pre-filled with the harvard.wav sample transcript) |

3. Click **Generate Speech**.
4. The audio player appears — playback starts automatically.
5. Click **⬇ Download WAV** to save the file locally.

---

## Implementation

### Architecture

```
Browser
  │  HTTP (port 5000)
  ▼
FastAPI  ──  app.py
  │  HTTP (loopback)
  ├── llama-server  (port 8081)  ← Mistral
  ├── whisper-server (port 8082) ← Whisper
  └── Python / qwen_api.py (port 8083) ← Qwen3 TTS
```

The Hub acts as a **reverse proxy + process manager**:
- It can start and stop model server processes via `subprocess.Popen`.
- All model API calls are proxied through the Hub so the browser only ever talks to one origin (no CORS issues, no credentials exposed).

---

### Backend (app.py)

**Key libraries**

| Library | Role |
|---------|------|
| `fastapi` | API framework and static file serving |
| `uvicorn` | ASGI server |
| `httpx` | Async HTTP client for proxying to model servers |
| `python-multipart` | Parsing `multipart/form-data` (audio uploads) |

**Process management**

Each model is started with `subprocess.Popen(..., start_new_session=True)`. The `start_new_session` flag creates a new OS process group so that `os.killpg` can terminate the entire tree (including child threads) on stop, not just the parent PID.

On FastAPI shutdown (via `lifespan`), any managed processes that are still alive receive `SIGTERM` with a 3-second grace period before `SIGKILL`.

**Port-check health detection**

```python
def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        try:
            s.connect(("127.0.0.1", port))
            return True
        except OSError:
            return False
```

This lightweight TCP probe runs on every `/api/status` poll (every 4 s from the browser) and detects externally-started model servers too.

---

### API Reference

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/models` | Metadata for all registered models |
| `GET` | `/api/status` | Running/managed state for each model |
| `POST` | `/api/start/{model_id}` | Launch a model server process |
| `POST` | `/api/stop/{model_id}` | Terminate a managed model server |
| `POST` | `/api/chat` | Send a chat message to Mistral |
| `POST` | `/api/transcribe` | Upload audio for Whisper transcription |
| `POST` | `/api/tts` | Generate speech with Qwen3 TTS |

**POST /api/chat** — JSON body

```json
{
  "messages": [
    { "role": "user", "content": "What is a VLAN?" }
  ],
  "max_tokens": 500
}
```

**POST /api/transcribe** — `multipart/form-data`

| Field | Type | Description |
|-------|------|-------------|
| `file` | binary | Audio file (WAV, MP3, etc.) |

**POST /api/tts** — `multipart/form-data`

| Field | Type | Description |
|-------|------|-------------|
| `text` | string | Text to convert |
| `language` | string | Language name (default: `English`) |
| `ref_text` | string | Transcript of the reference audio |
| `ref_audio` | binary | Reference voice audio file |

---

### Frontend (static/index.html)

A single self-contained HTML file — no build step, no npm, no frameworks.

| Concern | Implementation |
|---------|---------------|
| Layout | CSS Grid + Flexbox, dark theme with CSS custom properties |
| Routing | Show/hide `<div class="panel">` elements based on model type (`chat`, `stt`, `tts`) |
| State | Plain JS variables (`models`, `status`, `history`, `ttsBlob`) |
| Status polling | `setInterval(pollStatus, 4000)` — `fetch('/api/status')` every 4 seconds |
| Chat history | Array of `{role, content}` objects sent in full on each request |
| Audio output | `URL.createObjectURL(blob)` bound to an `<audio>` element; cleaned up on next generation |
| Drag-and-drop | `ondragover` / `ondrop` handlers write to a hidden `<input type="file">` via `DataTransfer` |

---

### Model Configurations

Model parameters are declared in the `MODEL_CONFIGS` dict in [app.py](app.py) and map directly to the CLI commands documented in [main.md](main.md).

| Key | Model | Port | Command |
|-----|-------|------|---------|
| `mistral` | Mistral-7B-Instruct-v0.3-Q8_0 | 8081 | `llama-server` |
| `whisper` | Whisper Large v3 | 8082 | `whisper-server` |
| `qwen3tts` | Qwen3 TTS | 8083 | `python qwen_api.py` |

To add a new model, add an entry to `MODEL_CONFIGS` following the same shape and add the corresponding panel HTML and JS handler in `static/index.html`.
# llms_test_interface
