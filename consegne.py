# Consegne TD: server MCP (Telegram + Podcast + PDF, single file) for the Vibe Work custom connector.
#
# requirements.txt:
#   fastmcp>=2.3
#   requests>=2.31
#   lameenc>=1.8
#
# Environment variables (set them on the host, never in this file):
#   TELEGRAM_BOT_TOKEN  required, token of the Telegram bot
#   TELEGRAM_CHAT_ID    optional, default chat id used when a tool omits chat_id
#   AUTH_TOKEN          recommended, Bearer token the Vibe connector must present
#   GH_PODCAST_TOKEN    required only by the podcast_* tools: fine-grained GitHub
#                       PAT with Contents Read/Write on the podcast repository
#   MISTRAL_API_KEY     required only by podcast_episode_from_text: Mistral API
#                       key used for the server-side Voxtral TTS synthesis
#
# Start command (Render/Fly/railway, PORT is provided by the platform):
#   uvicorn telegram_mcp:app --host 0.0.0.0 --port $PORT
# or simply: python consegne.py

import array
import base64
import binascii
import io
import math
import os
import re
import sys
import textwrap
import time
import uuid
import wave

import requests
from fastmcp import FastMCP

try:
    import lameenc
except ImportError:
    lameenc = None  # encoder LAME assente: la normalizzazione WAV->MP3 non e' disponibile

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

# --- Server-side TTS synthesis (Voxtral) for podcast_episode_from_text ---
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "")
TTS_API = "https://api.mistral.ai/v1/audio/speech"
TTS_MODEL = "voxtral-mini-tts-3-0"
TTS_DEFAULT_VOICE = "voice_590"  # Harriet
TTS_MAX_CHARS = 2500
NORM_TARGET_DB = -1.0  # picco cible della normalizzazione (dBFS)
NORM_MP3_BITRATE = 64  # kbps per canale nell'MP3 codificato con LAME

# MPEG-2 Layer III bitrate and sample-rate tables (same as mp3fix.py).
BR_MPEG2 = {1: 8, 2: 16, 3: 24, 4: 32, 5: 40, 6: 48, 7: 56,
            8: 64, 9: 80, 10: 96, 11: 112, 12: 128, 13: 144, 14: 160}
SR_MPEG2 = {0: 22050, 1: 24000, 2: 16000}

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

mcp = FastMCP("consegne")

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


# --- Server-side TTS synthesis (port of synth.py / mp3fix.py) ---


def _tts_split_chunks(text: str, max_len: int = TTS_MAX_CHARS) -> list[str]:
    """Split TTS text into chunks of whole sentences (same logic as synth.py)."""
    sentences = text.replace("\n", " ").split(". ")
    chunks: list[str] = []
    cur = ""
    for s in sentences:
        part = s if s.endswith(".") else s + "."
        if len(cur) + len(part) + 1 > max_len and cur:
            chunks.append(cur.strip())
            cur = part
        else:
            cur = (cur + " " + part).strip() if cur else part
        while len(cur) > max_len:
            chunks.append(cur[:max_len])
            cur = cur[max_len:]
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def _strip_id3(mp3: bytes) -> bytes:
    if mp3[:3] == b"ID3":
        size = (((mp3[6] & 0x7F) << 21) | ((mp3[7] & 0x7F) << 14)
                | ((mp3[8] & 0x7F) << 7) | (mp3[9] & 0x7F))
        return mp3[10 + size:]
    return mp3


def _strip_leading_xing(audio: bytes) -> bytes:
    """Remove a leading Xing/Info frame (each TTS API response carries one
    declaring only that chunk's duration; left in place it makes podcast apps
    stop playback at the first chunk's length)."""
    if len(audio) < 21 or audio[13:17] not in (b"Xing", b"Info"):
        return audio
    if audio[0] != 0xFF or (audio[1] & 0xE0) != 0xE0:
        return audio
    b1, b2 = audio[1], audio[2]
    ver = (b1 >> 3) & 3
    layer = (b1 >> 1) & 3
    br_i = (b2 >> 4) & 15
    sr_i = (b2 >> 2) & 3
    if ver != 2 or layer != 1 or br_i not in BR_MPEG2 or sr_i not in SR_MPEG2:
        return audio
    fl = 72 * BR_MPEG2[br_i] * 1000 // SR_MPEG2[sr_i] + (1 if (b2 & 1) else 0)
    return audio[fl:]


def _tts_speak(chunk: str, voice: str, fmt: str = "mp3") -> bytes:
    """Synthesize one text chunk with the Mistral TTS API, with retries.
    fmt: "mp3" (default) or "wav" (PCM 16-bit, used for normalization)."""
    body = {"model": TTS_MODEL, "input": chunk, "voice_id": voice,
            "response_format": fmt}
    headers = {"Authorization": "Bearer " + MISTRAL_API_KEY}
    last_err: Exception = RuntimeError("TTS synthesis failed")
    for attempt in range(3):
        try:
            r = requests.post(TTS_API, json=body, headers=headers, timeout=300)
            if r.status_code >= 400:
                last_err = RuntimeError(
                    f"TTS HTTP {r.status_code}: {r.text[:200]}")
            elif "json" in r.headers.get("Content-Type", ""):
                return base64.b64decode(r.json()["audio_data"])
            else:
                return r.content
        except (requests.RequestException, ValueError) as e:
            last_err = e
        if attempt < 2:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"TTS synthesis failed after 3 attempts: {last_err}")


def _tts_synthesize(text: str, voice: str) -> bytes:
    """Synthesize the full text chunk by chunk and concatenate the MP3s.

    Every API response is stripped of its ID3 tag and of its Xing/Info frame
    (which declares only that chunk's duration), so the concatenated audio
    gets exactly one Xing header from _mp3_xing_fix.
    """
    if not MISTRAL_API_KEY:
        raise RuntimeError("MISTRAL_API_KEY is not set on the server")
    chunks = _tts_split_chunks(text.strip())
    if not chunks:
        raise RuntimeError("TTS text is empty")
    out = b""
    for c in chunks:
        out += _strip_leading_xing(_strip_id3(_tts_speak(c, voice)))
    return out


# --- Normalizzazione a -1 dBFS: sintesi WAV, misura del picco, guadagno PCM, ---
# --- codifica MP3 con LAME (lameenc). Una sola chiamata TTS per chunk.     ---


def _wav_to_pcm(wav_bytes: bytes) -> tuple[bytes, int, int]:
    """Return (pcm 16-bit, sample_rate, channels) from a WAV byte string."""
    w = wave.open(io.BytesIO(wav_bytes))
    if w.getsampwidth() != 2 or w.getcomptype() != "NONE":
        raise RuntimeError("formato WAV inatteso (atteso PCM 16-bit non compresso)")
    pcm = w.readframes(w.getnframes())
    return pcm, w.getframerate(), w.getnchannels()


def _pcm_samples(pcm: bytes) -> array.array:
    """Decode little-endian 16-bit PCM into an array of signed samples."""
    arr = array.array("h")
    arr.frombytes(pcm)
    if sys.byteorder == "big":
        arr.byteswap()
    return arr


def _pcm_peak_db(pcm: bytes) -> float:
    """Peak level of 16-bit PCM in dBFS (0 dBFS = full scale)."""
    peak = 0
    for v in _pcm_samples(pcm):
        a = -v if v < 0 else v
        if a > peak:
            peak = a
    if peak == 0:
        return -99.0
    return 20 * math.log10(peak / 32768)


def _pcm_apply_gain(pcm: bytes, gain_db: float) -> bytes:
    """Apply a gain in dB to 16-bit PCM, clamping to the valid range."""
    factor = 10 ** (gain_db / 20)
    out = array.array("h", (max(-32768, min(32767, int(round(v * factor))))
                            for v in _pcm_samples(pcm)))
    if sys.byteorder == "big":
        out.byteswap()
    return out.tobytes()


def _pcm_encode_mp3(pcm: bytes, sample_rate: int, channels: int) -> bytes:
    """Encode 16-bit PCM to MP3 with LAME. LAME writes its own Xing/Info
    header with the correct duration of the whole stream."""
    if lameenc is None:
        raise RuntimeError("lameenc non installato sul server")
    enc = lameenc.Encoder()
    enc.set_bit_rate(NORM_MP3_BITRATE * channels)
    enc.set_in_sample_rate(sample_rate)
    enc.set_channels(channels)
    enc.set_quality(2)  # 2 = alta qualita', 7 = veloce
    return enc.encode(pcm) + enc.flush()


def _tts_synthesize_normalized(text: str, voice: str) -> tuple[bytes, int, dict]:
    """Synthesize the text as WAV chunks, measure the peak on the actual
    audio, apply the gain needed to reach NORM_TARGET_DB and encode one MP3.

    Unlike the twin-WAV approach of norm.py, the peak is measured on the very
    same audio that gets published, so no safety margin is needed and only one
    TTS call per chunk is made. Return (mp3, duration_seconds, info).
    Raises on any failure: the caller falls back to the unnormalized path.
    """
    if not MISTRAL_API_KEY:
        raise RuntimeError("MISTRAL_API_KEY is not set on the server")
    if lameenc is None:
        raise RuntimeError("lameenc non installato: normalizzazione non disponibile")
    chunks = _tts_split_chunks(text.strip())
    if not chunks:
        raise RuntimeError("TTS text is empty")
    pcms: list[bytes] = []
    sample_rate = 0
    channels = 0
    peak = -99.0
    for c in chunks:
        pcm, sr, ch = _wav_to_pcm(_tts_speak(c, voice, fmt="wav"))
        if sample_rate and (sr != sample_rate or ch != channels):
            raise RuntimeError("chunk WAV con sample rate/canali incoerenti")
        sample_rate, channels = sr, ch
        peak = max(peak, _pcm_peak_db(pcm))
        pcms.append(pcm)
    gain_db = NORM_TARGET_DB - peak
    pcm_all = b"".join(_pcm_apply_gain(p, gain_db) for p in pcms)
    mp3 = _pcm_encode_mp3(pcm_all, sample_rate, channels)
    total_samples = len(pcm_all) // (2 * channels)
    duration = int(round(total_samples / sample_rate))
    # lameenc non scrive l'header Xing: lo aggiungiamo con _mp3_xing_fix,
    # come nel percorso MP3 dell'API. Se non applicabile (es. MPEG-1),
    # tieni l'MP3 di LAME e la durata calcolata sul PCM.
    xing = False
    try:
        mp3, duration = _mp3_xing_fix(mp3)
        xing = True
    except Exception:
        pass
    info = {"normalized": True, "peak_db_before": round(peak, 2),
            "gain_db": round(gain_db, 2), "target_db": NORM_TARGET_DB,
            "sample_rate": sample_rate, "channels": channels,
            "bitrate_kbps": NORM_MP3_BITRATE * channels,
            "xing_header": xing}
    return mp3, duration, info


def _mp3_xing_fix(data: bytes) -> tuple[bytes, int]:
    """Port of mp3fix.py, hardened: strip any leading Xing/Info frame, count
    the real frames and prepend exactly one Xing header for the whole file.
    Return (mp3, duration seconds)."""
    id3 = b""
    i = 0
    if data[:3] == b"ID3":
        id3_len = (((data[6] & 0x7F) << 21) | ((data[7] & 0x7F) << 14)
                   | ((data[8] & 0x7F) << 7) | (data[9] & 0x7F))
        id3 = data[:10 + id3_len]
        i = len(id3)
    audio = _strip_leading_xing(data[i:])
    offset = 0
    frames = 0
    audio_bytes = 0
    sr = 22050
    chain_ok = True
    while offset < len(audio) - 4:
        if audio[offset] == 0xFF and (audio[offset + 1] & 0xE0) == 0xE0:
            b1, b2 = audio[offset + 1], audio[offset + 2]
            ver = (b1 >> 3) & 3
            layer = (b1 >> 1) & 3
            br_i = (b2 >> 4) & 15
            sr_i = (b2 >> 2) & 3
            if ver == 2 and layer == 1 and br_i in BR_MPEG2 and sr_i in SR_MPEG2:
                br = BR_MPEG2[br_i] * 1000
                sr = SR_MPEG2[sr_i]
                fl = 72 * br // sr + (1 if (b2 & 1) else 0)
                frames += 1
                audio_bytes += fl
                offset += fl
                continue
        chain_ok = False
        offset += 1
    if frames == 0 or not chain_ok:
        raise RuntimeError("synthesized MP3 is not a valid MPEG-2 Layer III chain")
    duration = frames * 576 / sr
    avg_bps = audio_bytes * 8 / duration
    best = min((b for b in BR_MPEG2.values() if 72 * b * 1000 // sr >= 29),
               key=lambda b: abs(b * 1000 - avg_bps))
    br_i = [k for k, v in BR_MPEG2.items() if v == best][0]
    sr_i = [k for k, v in SR_MPEG2.items() if v == sr][0]
    fl = 72 * best * 1000 // sr
    frame = bytearray(fl)
    # l'indice di sample rate nel header del frame Xing deve essere quello
    # reale del flusso (prima era fisso 0 = 22050 Hz, errato a 24000 Hz)
    frame[0:4] = bytes([0xFF, 0xF3, (br_i << 4) | (sr_i << 2), 0xC4])
    frame[13:17] = b"Xing"
    frame[17:21] = (3).to_bytes(4, "big")
    frame[21:25] = frames.to_bytes(4, "big")
    frame[25:29] = audio_bytes.to_bytes(4, "big")
    return id3 + bytes(frame) + audio, int(round(duration))


def _publish_episode(filename: str, title: str, pub_date: str,
                     description: str, audio: bytes, duration: int) -> dict:
    """Commit the MP3 to the repo, update feed.xml, return episode metadata."""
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
        "duration_seconds": duration,
        "pub_date": pub_date,
    }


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
        return _publish_episode(filename, title, pub_date, description, audio, duration)
    finally:
        _sessions.pop(session_id, None)


@mcp.tool
def podcast_episode_from_text(
    text: str,
    filename: str,
    title: str,
    pub_date: str = "",
    description: str = "",
    voice_id: str = "",
) -> dict:
    """Synthesize an MP3 from TTS text on the server and publish it as a podcast episode.

    Preferred over podcast_upload_* for episodes: only the text (a few KB)
    travels through the conversation. The MP3 is synthesized server-side with
    the Mistral TTS API (MISTRAL_API_KEY in the server environment) and
    published to GitHub Pages directly.

    Normalization (dal 22/12/2026): the text is synthesized as WAV, the peak
    is measured on the actual audio, the gain to reach -1 dBFS is applied to
    the PCM samples and the MP3 is encoded locally with LAME (lameenc, one
    TTS call per chunk). If anything fails (lameenc missing, unexpected WAV
    format, TTS error), the tool falls back to the previous behavior: MP3
    synthesized by the API, Xing fix, no normalization. The result dict
    carries a "normalization" field describing what happened.

    text: full TTS text, plain text with real accented characters.
    filename: MP3 name in the repo, e.g. riepilogo-newsletter-2026-12-05.mp3
    title: episode title shown in podcast apps.
    pub_date: RFC 822 date string; empty = now.
    description: short episode summary.
    voice_id: empty = voice_590 (Harriet).
    """
    if "/" in filename or "\\" in filename or ".." in filename:
        raise RuntimeError("invalid episode filename")
    if not filename.endswith(".mp3"):
        raise RuntimeError("episode filename must end with .mp3")
    voice = (voice_id or "").strip() or TTS_DEFAULT_VOICE
    try:
        audio, duration, norm_info = _tts_synthesize_normalized(text, voice)
    except Exception as e:
        # Mai bloccare la pubblicazione: fallback senza normalizzazione.
        audio, duration = _mp3_xing_fix(_tts_synthesize(text, voice))
        norm_info = {"normalized": False, "fallback_reason": str(e)[:300]}
    result = _publish_episode(filename, title, pub_date, description, audio, duration)
    result["normalization"] = norm_info
    return result




# --- Server-side PDF generation (port of mkpdf.py) for send_pdf_from_text ---


def _fnv1a(data: bytes) -> int:
    """FNV-1a 32-bit hash of raw bytes (same hash the pipelines compute)."""
    h = 2166136261
    for b in data:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def _build_pdf(text: str) -> tuple[bytes, int]:
    """Port of mkpdf.py: render markdown/plain text to a simple Helvetica PDF.

    Pure stdlib: WinAnsi encoding, A4, Helvetica/Helvetica-Bold. Identical
    output to the pipeline-side mkpdf.py for the same input text.
    Return (pdf_bytes, page_count).
    """
    W, H = 595, 842  # A4 in punti
    ML, MR, MT, MB = 50, 50, 60, 55
    MAXW = W - ML - MR

    REPL = {"\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'",
            "\u201c": '"', "\u201d": '"', "\u00ab": '"', "\u00bb": '"',
            "\u2026": "...", "\u20ac": "euro ", "\u2022": "-",
            "\u00a0": " ", "\u2192": "->", "\u2190": "<-"}

    def sanitize(s):
        for k, v in REPL.items():
            s = s.replace(k, v)
        return s.encode("latin-1", "replace").decode("latin-1")

    def esc(s):
        return s.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")

    def clean_inline(s):
        s = s.replace("**", "").replace("__", "")
        return re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)

    src = text.splitlines()
    pages = []  # lista di content stream (liste di stringhe)
    cur = []
    state = {"y": H - MT}

    def newpage():
        pages.append(cur[:] if cur else [""])
        cur.clear()
        state["y"] = H - MT

    def put(txt, size, bold, gap_after):
        char_w = size * 0.5
        max_chars = max(10, int(MAXW / char_w))
        lines = textwrap.wrap(txt, width=max_chars) or [""]
        for ln in lines:
            if state["y"] - (size + 2) < MB:
                newpage()
            f = "/F2" if bold else "/F1"
            cur.append(f"BT {f} {size} Tf {ML} {state['y']:.1f} Td ({esc(ln)}) Tj ET")
            state["y"] -= size + 2
        state["y"] -= gap_after

    for raw in src:
        line = raw.rstrip()
        if not line.strip():
            state["y"] -= 6
            continue
        if line.startswith("# "):
            put(sanitize(clean_inline(line[2:]).strip()), 16, True, 6)
        elif line.startswith("## "):
            put(sanitize(clean_inline(line[3:]).strip()), 13, True, 4)
        elif line.startswith("### "):
            put(sanitize(clean_inline(line[4:]).strip()), 11, True, 3)
        elif line.lstrip().startswith(("- ", "* ")):
            put("- " + sanitize(clean_inline(line.lstrip()[2:]).strip()), 11, False, 3)
        else:
            put(sanitize(clean_inline(line).strip()), 11, False, 3)
    if cur:
        pages.append(cur[:])

    n_pages = len(pages)
    objs = []
    page_ids = [5 + 2 * i for i in range(n_pages)]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objs.append("<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>")
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    for i, cont in enumerate(pages):
        stream = "\n".join(cont)
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W} {H}] "
                    f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {6 + 2*i} 0 R >>")
        objs.append(f"<< /Length {len(stream.encode('latin-1'))} >>\nstream\n{stream}\nendstream")

    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for n, o in enumerate(objs, start=1):
        offsets.append(len(buf))
        buf.extend(f"{n} 0 obj\n{o}\nendobj\n".encode("latin-1"))
    xref = len(buf)
    buf.extend(f"xref\n0 {len(objs)+1}\n".encode())
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(buf), n_pages


@mcp.tool
def send_pdf_from_text(
    text: str,
    filename: str,
    caption: str = "",
    chat_id: str = "",
    expected_fnv: int = 0,
) -> dict:
    """Build a PDF from markdown text on the server and send it as a Telegram document.

    Preferred over send_document / upload_start / upload_chunk for PDFs: only
    the text (a few KB) travels through the conversation. The PDF is generated
    server-side with the same renderer as the pipeline's mkpdf.py (pure stdlib,
    Helvetica, A4) and sent directly with the Bot API.

    text: full markdown source of the PDF.
    filename: document name shown in Telegram, must end with .pdf,
        e.g. riepilogo-news-ai-2026-12-11.pdf
    caption: optional caption (max 1024 chars).
    chat_id: omitted = default chat.
    expected_fnv: optional FNV-1a 32-bit hash of the UTF-8 bytes of text.
        When non-zero, the server recomputes the hash of the received text
        and refuses to send anything if it does not match.
    """
    if "/" in filename or "\\" in filename or ".." in filename:
        raise RuntimeError("invalid document filename")
    if not filename.endswith(".pdf"):
        raise RuntimeError("document filename must end with .pdf")
    if not text.strip():
        raise RuntimeError("PDF text is empty")
    if expected_fnv:
        actual = _fnv1a(text.encode("utf-8"))
        if actual != expected_fnv:
            raise RuntimeError(
                f"text hash mismatch: expected {expected_fnv}, got {actual}; "
                "refusing to build and send the PDF")
    pdf, n_pages = _build_pdf(text)
    params = {"chat_id": _chat(chat_id)}
    if caption:
        params["caption"] = caption[:1024]
    files = {"document": (filename, pdf, "application/pdf")}
    result = _api("sendDocument", params, files)
    result["pages"] = n_pages
    result["pdf_bytes"] = len(pdf)
    return result


# --- ASGI app with Bearer authentication ---

_asgi_app = mcp.http_app()


class BearerAuthMiddleware:
    """Rejects requests whose Authorization header does not match AUTH_TOKEN."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        # Keep-alive endpoint per il cronjob di Render (wakeup dyno): risponde
        # 200 "ok" senza side effect e SENZA richiedere il Bearer token, cosi' la
        # chiamata del cronjob sveglia il servizio anche senza credenziali.
        if scope.get("path") in ("/ping", "/health"):
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"text/plain; charset=utf-8")],
                }
            )
            await send({"type": "http.response.body", "body": b"ok"})
            return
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
