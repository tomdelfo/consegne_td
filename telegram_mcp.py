# Telegram + Podcast MCP server (single file) for the Vibe Work custom connector.
#
# requirements.txt:
#   fastmcp>=2.3
#   requests>=2.31
#
# Environment variables (set them on the host, never in this file):
#   TELEGRAM_BOT_TOKEN  required, token of the Telegram bot
#   TELEGRAM_CHAT_ID    optional, default chat id used when a tool omits chat_id
#   AUTH_TOKEN          recommended, Bearer token the Vibe connector must present
#   GH_PODCAST_TOKEN    required only by the podcast_* tools: fine-grained GitHub
#                       PAT with Contents Read/Write on the podcast repository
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

# --- Podcast publishing (GitHub Pages) ---
GH_PODCAST_TOKEN = os.environ.get("GH_PODCAST_TOKEN", "")
GH_API_URL = "https://api.github.com"
PODCAST_OWNER = "tomdelfo"
PODCAST_REPO = "audio-notes"
PODCAST_BRANCH = "main"
PODCAST_SITE = "https://tomdelfo.github.io/audio-notes"

FEED_SKELETON = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" '
    'xmlns:content="http://purl.org/rss/1.0/modules/content/">\n'
    "  <channel>\n"
    "    <title>Riepiloghi</title>\n"
    f"    <link>{PODCAST_SITE}/</link>\n"
    "    <language>it</language>\n"
    "    <copyright>Tommaso Delfanti</copyright>\n"
    "    <description>Riepiloghi vocali delle newsletter e delle notizie "
    "sull'intelligenza artificiale, generati con voce sintetica.</description>\n"
    "    <itunes:author>Tommaso Delfanti</itunes:author>\n"
    "    <itunes:summary>Riepiloghi vocali delle newsletter e delle notizie "
    "sull'intelligenza artificiale.</itunes:summary>\n"
    '    <itunes:category text="News"/>\n'
    "    <itunes:explicit>false</itunes:explicit>\n"
    "  </channel>\n"
    "</rss>\n"
)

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


# --- GitHub helpers for the podcast tools ---

def _xml_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _gh(method: str, path: str, json_body: dict | None = None) -> dict:
    """Call the GitHub REST API with GH_PODCAST_TOKEN, raising on failure."""
    if not GH_PODCAST_TOKEN:
        raise RuntimeError("GH_PODCAST_TOKEN is not set on the server")
    url = f"{GH_API_URL}{path}"
    headers = {
        "Authorization": f"Bearer {GH_PODCAST_TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    try:
        if json_body is not None:
            r = requests.request(method, url, headers=headers, json=json_body, timeout=120)
        else:
            r = requests.request(method, url, headers=headers, timeout=120)
    except requests.RequestException as e:
        raise RuntimeError(f"network error calling GitHub {path}: {e}") from e
    if r.status_code == 404:
        raise FileNotFoundError(path)
    if r.status_code >= 400:
        raise RuntimeError(f"GitHub {method} {path} failed, HTTP {r.status_code}: {r.text[:300]}")
    return r.json() if r.content else {}


def _gh_contents_path(path: str) -> str:
    return f"/repos/{PODCAST_OWNER}/{PODCAST_REPO}/contents/{path}?ref={PODCAST_BRANCH}"


def _gh_put_file(path: str, message: str, data: bytes) -> dict:
    """Create or update a file in the podcast repo via the contents API."""
    body: dict = {
        "message": message,
        "content": base64.b64encode(data).decode(),
        "branch": PODCAST_BRANCH,
    }
    try:
        existing = _gh("GET", _gh_contents_path(path))
        body["sha"] = existing["sha"]
    except FileNotFoundError:
        pass
    return _gh("PUT", _gh_contents_path(path), body)


def _gh_get_text_file(path: str) -> tuple[str, str]:
    """Return (text, sha) of a text file in the podcast repo."""
    j = _gh("GET", _gh_contents_path(path))
    return base64.b64decode(j["content"]).decode("utf-8"), j["sha"]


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


# --- Podcast tools: publish episodes on GitHub Pages ---


@mcp.tool
def podcast_upload_start(filename: str) -> dict:
    """Start a chunked upload for a podcast episode.

    filename: name the MP3 will have in the repo, e.g. riepilogo-newsletter-2026-12-05.mp3
    """
    if "/" in filename or "\\" in filename or ".." in filename:
        raise RuntimeError("invalid episode filename")
    _prune_sessions()
    session_id = uuid.uuid4().hex
    _sessions[session_id] = {
        "data": bytearray(),
        "last_used": time.time(),
        "podcast_filename": filename,
    }
    return {"session_id": session_id, "filename": filename}


@mcp.tool
def podcast_upload_chunk(session_id: str, data_b64: str) -> dict:
    """Append one base64 chunk (about 600 KB of base64 per chunk) to a podcast upload."""
    s = _session(session_id)
    if "podcast_filename" not in s:
        raise RuntimeError("session is not a podcast upload")
    chunk = _decode_b64(data_b64)
    if len(s["data"]) + len(chunk) > MAX_SESSION_BYTES:
        raise RuntimeError("upload session exceeds size limit")
    s["data"] += chunk
    return {"session_id": session_id, "bytes_received": len(s["data"])}


@mcp.tool
def podcast_publish(
    session_id: str,
    title: str,
    pub_date: str = "",
    duration: int = 0,
    description: str = "",
) -> dict:
    """Publish the uploaded MP3 as a podcast episode and update the RSS feed.

    title: episode title shown in podcast apps.
    pub_date: RFC 822 date string; empty = now.
    duration: episode duration in seconds (from mp3fix).
    description: short episode summary.

    The MP3 is committed to episodes/<filename> and feed.xml is updated in the
    podcast repository; GitHub Pages serves both. Re-publishing the same
    filename updates the audio but does not duplicate the feed item.
    """
    s = _session(session_id)
    if "podcast_filename" not in s:
        raise RuntimeError("session is not a podcast upload")
    filename = s["podcast_filename"]
    audio = bytes(s["data"])
    try:
        if not audio:
            raise RuntimeError("upload session is empty")
        if not filename.endswith(".mp3"):
            raise RuntimeError("episode filename must end with .mp3")
        if not pub_date:
            pub_date = time.strftime("%a, %d %b %Y %H:%M:%S +0000", time.gmtime())
        guid = filename[:-4]

        _gh_put_file(f"episodes/{filename}", f"episode {filename}", audio)

        try:
            feed, _ = _gh_get_text_file("feed.xml")
        except FileNotFoundError:
            feed = FEED_SKELETON

        if guid not in feed:
            item_lines = [
                "    <item>",
                f"      <title>{_xml_escape(title)}</title>",
                f"      <description>{_xml_escape(description or title)}</description>",
                f"      <pubDate>{_xml_escape(pub_date)}</pubDate>",
                f'      <guid isPermaLink="false">{_xml_escape(guid)}</guid>',
                f'      <enclosure url="{PODCAST_SITE}/episodes/{filename}" '
                f'length="{len(audio)}" type="audio/mpeg"/>',
                f"      <itunes:duration>{duration if duration > 0 else 0}</itunes:duration>",
                "      <itunes:episodeType>full</itunes:episodeType>",
                "    </item>",
            ]
            item = "\n".join(item_lines) + "\n"
            marker = "  </channel>"
            if marker not in feed:
                raise RuntimeError("feed.xml has an unexpected format: no </channel> marker")
            feed = feed.replace(marker, item + marker, 1)
            _gh_put_file("feed.xml", f"feed: add {guid}", feed.encode("utf-8"))

        return {
            "episode_url": f"{PODCAST_SITE}/episodes/{filename}",
            "feed_url": f"{PODCAST_SITE}/feed.xml",
            "guid": guid,
            "bytes": len(audio),
            "pub_date": pub_date,
        }
    finally:
        _sessions.pop(session_id, None)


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
