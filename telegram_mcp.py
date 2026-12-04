# Telegram MCP server (single file) for the Vibe Work custom connector.
#
# requirements.txt:
#   fastmcp>=2.3
#   requests>=2.31
#
# Environment variables (set them on the host, never in this file):
#   TELEGRAM_BOT_TOKEN  required, token of the Telegram bot
#   TELEGRAM_CHAT_ID    optional, default chat id used when a tool omits chat_id
#   AUTH_TOKEN          recommended, Bearer token the Vibe connector must present
#
# Start command (Render/Fly/railway, PORT is provided by the platform):
#   uvicorn telegram_mcp:app --host 0.0.0.0 --port $PORT
# or simply: python telegram_mcp.py

import base64
import binascii
import os
import time
import uuid

import requests
from fastmcp import FastMCP

BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
DEFAULT_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
AUTH_TOKEN = os.environ.get("AUTH_TOKEN", "")
API = "https://api.telegram.org/bot" + BOT_TOKEN

MAX_SESSION_BYTES = 64 * 1024 * 1024
SESSION_TTL_SECONDS = 30 * 60

mcp = FastMCP("telegram")

# In-memory upload sessions for large files sent in chunks.
_sessions: dict[str, dict] = {}


def _api(method: str, params: dict | None = None, files: dict | None = None) -> dict:
    """Call the Telegram Bot API and return the result dict, raising on failure."""
    try:
        r = requests.post(f"{API}/{method}", data=params or {}, files=files, timeout=180)
    except requests.RequestException as e:
        raise RuntimeError(f"network error calling {method}: {e}") from e
    try:
        body = r.json()
    except ValueError:
        raise RuntimeError(f"{method} returned non-JSON response, HTTP {r.status_code}")
    if not body.get("ok"):
        raise RuntimeError(f"{method} failed, HTTP {r.status_code}: {body.get('description', body)}")
    return body["result"]


def _chat(chat_id: str) -> str:
    cid = (chat_id or "").strip() or DEFAULT_CHAT_ID
    if not cid:
        raise RuntimeError("no chat_id given and TELEGRAM_CHAT_ID is not set")
    return cid


def _decode_b64(data_b64: str) -> bytes:
    try:
        return base64.b64decode(data_b64, validate=True)
    except (binascii.Error, ValueError) as e:
        raise RuntimeError(f"invalid base64 payload: {e}") from e


def _session(session_id: str) -> dict:
    _prune_sessions()
    s = _sessions.get(session_id)
    if s is None:
        raise RuntimeError(f"unknown or expired upload session: {session_id}")
    s["last_used"] = time.time()
    return s


def _prune_sessions() -> None:
    now = time.time()
    stale = [k for k, v in _sessions.items() if now - v["last_used"] > SESSION_TTL_SECONDS]
    for k in stale:
        _sessions.pop(k, None)


@mcp.tool
def get_me() -> dict:
    """Return the bot identity from Telegram. Use this to test the connector."""
    return _api("getMe")


@mcp.tool
def send_message(text: str, chat_id: str = "") -> dict:
    """Send a text message to Telegram. chat_id omitted = default chat."""
    return _api("sendMessage", {"chat_id": _chat(chat_id), "text": text})


@mcp.tool
def send_audio(
    audio_b64: str,
    title: str,
    caption: str = "",
    duration: int = 0,
    performer: str = "",
    chat_id: str = "",
) -> dict:
    """Send an MP3 as a Telegram audio track, in a single call.

    audio_b64: base64 of the MP3 bytes. For files larger than a few MB
    prefer upload_start / upload_chunk / send_audio_upload.
    """
    audio = _decode_b64(audio_b64)
    params = {"chat_id": _chat(chat_id), "title": title}
    if caption:
        params["caption"] = caption[:1024]
    if duration > 0:
        params["duration"] = str(duration)
    if performer:
        params["performer"] = performer
    files = {"audio": ("audio.mp3", audio, "audio/mpeg")}
    return _api("sendAudio", params, files)


@mcp.tool
def send_document(
    file_b64: str,
    filename: str,
    caption: str = "",
    chat_id: str = "",
) -> dict:
    """Send a file as a Telegram document, in a single call.

    file_b64: base64 of the file bytes.
    """
    data = _decode_b64(file_b64)
    params = {"chat_id": _chat(chat_id)}
    if caption:
        params["caption"] = caption[:1024]
    files = {"document": (filename, data, "application/octet-stream")}
    return _api("sendDocument", params, files)


@mcp.tool
def upload_start() -> dict:
    """Start a chunked upload session for a large file. Returns session_id."""
    _prune_sessions()
    session_id = uuid.uuid4().hex
    _sessions[session_id] = {"data": bytearray(), "last_used": time.time()}
    return {"session_id": session_id}


@mcp.tool
def upload_chunk(session_id: str, data_b64: str) -> dict:
    """Append one base64 chunk (about 512 KB of raw data per chunk) to a session."""
    s = _session(session_id)
    chunk = _decode_b64(data_b64)
    if len(s["data"]) + len(chunk) > MAX_SESSION_BYTES:
        raise RuntimeError("upload session exceeds size limit")
    s["data"] += chunk
    return {"session_id": session_id, "bytes_received": len(s["data"])}


@mcp.tool
def send_audio_upload(
    session_id: str,
    title: str,
    caption: str = "",
    duration: int = 0,
    performer: str = "",
    chat_id: str = "",
) -> dict:
    """Send the uploaded session content as a Telegram audio track, then close it."""
    s = _session(session_id)
    params = {"chat_id": _chat(chat_id), "title": title}
    if caption:
        params["caption"] = caption[:1024]
    if duration > 0:
        params["duration"] = str(duration)
    if performer:
        params["performer"] = performer
    files = {"audio": ("audio.mp3", bytes(s["data"]), "audio/mpeg")}
    try:
        return _api("sendAudio", params, files)
    finally:
        _sessions.pop(session_id, None)


@mcp.tool
def send_document_upload(
    session_id: str,
    filename: str,
    caption: str = "",
    chat_id: str = "",
) -> dict:
    """Send the uploaded session content as a Telegram document, then close it."""
    s = _session(session_id)
    params = {"chat_id": _chat(chat_id)}
    if caption:
        params["caption"] = caption[:1024]
    files = {"document": (filename, bytes(s["data"]), "application/octet-stream")}
    try:
        return _api("sendDocument", params, files)
    finally:
        _sessions.pop(session_id, None)


@mcp.tool
def discard_upload(session_id: str) -> dict:
    """Discard an upload session without sending."""
    _sessions.pop(session_id, None)
    return {"discarded": True}


# --- ASGI app with Bearer authentication ---

_asgi_app = mcp.http_app()


class BearerAuthMiddleware:
    """Rejects requests whose Authorization header does not match AUTH_TOKEN."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and AUTH_TOKEN:
            headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in scope.get("headers", [])
            }
            if headers.get("authorization", "") != "Bearer " + AUTH_TOKEN:
                await send(
                    {
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [(b"content-type", b"application/json")],
                    }
                )
                await send(
                    {"type": "http.response.body", "body": b'{"error":"unauthorized"}'}
                )
                return
        await self.app(scope, receive, send)


app = BearerAuthMiddleware(_asgi_app)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
