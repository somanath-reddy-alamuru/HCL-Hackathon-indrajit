"""Gemini wrapper: rate limiting, retries, JSON output, images, and a small disk cache."""
import hashlib
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

from .. import config

log = logging.getLogger("researchiq.llm")


class LLMUnavailable(Exception):
    """Gemini could not be reached or kept failing."""


class LLMBadOutput(Exception):
    """Gemini answered, but not with valid JSON."""


_client = None
_rate_lock = threading.Lock()
_last_call = 0.0


def get_client():
    global _client
    if not config.llm_configured():
        raise LLMUnavailable("GEMINI_API_KEY is not set")
    if _client is None:
        from google import genai
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def _wait_turn() -> None:
    global _last_call
    with _rate_lock:
        gap = config.GEMINI_MIN_INTERVAL - (time.time() - _last_call)
        if gap > 0:
            time.sleep(gap)
        _last_call = time.time()


_daily_limit_hit = False


def daily_limit_hit() -> bool:
    """True once Gemini has said the daily quota is used up; no more calls are made after that."""
    return _daily_limit_hit


def _is_daily_quota(msg: str) -> bool:
    return "429" in msg and ("PerDay" in msg or "per day" in msg)


def _minute_retry_delay(msg: str) -> Optional[float]:
    if "429" not in msg and "RESOURCE_EXHAUSTED" not in msg:
        return None
    m = re.search(r"retry in ([0-9.]+)s", msg)
    return min(float(m.group(1)) + 1, 90.0) if m else 30.0


def call_with_retry(fn, retries: int = 2):
    """Run a Gemini call; retry on errors with backoff; raise LLMUnavailable at the end.
    Daily-quota errors stop immediately (and block later calls) so no requests are wasted."""
    global _daily_limit_hit
    if _daily_limit_hit:
        raise LLMUnavailable("Gemini daily quota reached; no further calls until it resets")
    delay = 4.0
    for attempt in range(retries + 1):
        _wait_turn()
        try:
            return fn()
        except Exception as exc:  # network, quota, server errors
            msg = str(exc)
            if _is_daily_quota(msg):
                _daily_limit_hit = True
                log.error("Gemini daily quota reached; stopping Gemini calls.")
                raise LLMUnavailable(msg) from exc
            log.warning("Gemini call failed (attempt %d): %s", attempt + 1, msg[:300])
            if attempt == retries:
                raise LLMUnavailable(msg) from exc
            wait = _minute_retry_delay(msg)
            time.sleep(wait if wait is not None else delay)
            delay *= 2


def _parse_json(text: str) -> Any:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    return json.loads(text)


def generate_json(prompt: str, system: str, images: Optional[list[bytes]] = None,
                  temperature: float = 0.2) -> Any:
    """Ask Gemini for JSON. One repair attempt if the JSON is malformed."""
    from google.genai import types

    client = get_client()
    contents: list[Any] = []
    for img in images or []:
        contents.append(types.Part.from_bytes(data=img, mime_type="image/png"))
    contents.append(prompt)
    cfg = types.GenerateContentConfig(system_instruction=system, temperature=temperature,
                                      response_mime_type="application/json")

    resp = call_with_retry(lambda: client.models.generate_content(
        model=config.GEMINI_MODEL, contents=contents, config=cfg))
    try:
        return _parse_json(resp.text)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        repair = contents + [f"Your previous output was not valid JSON ({exc}). Return ONLY valid JSON."]
        resp = call_with_retry(lambda: client.models.generate_content(
            model=config.GEMINI_MODEL, contents=repair, config=cfg))
        try:
            return _parse_json(resp.text)
        except Exception as exc2:
            raise LLMBadOutput(str(exc2)) from exc2


# ---------- disk cache (committed to the repo, so deploys need no Gemini calls) ----------
class DiskCache:
    def __init__(self, name: str):
        self.path: Path = config.CACHE_DIR / f"{name}.json"
        self._lock = threading.Lock()
        self.data: dict = json.loads(self.path.read_text()) if self.path.exists() else {}

    @staticmethod
    def key(*parts: Any) -> str:
        h = hashlib.sha1()
        for p in parts:
            h.update(p if isinstance(p, bytes) else str(p).encode())
        return h.hexdigest()

    def get(self, key: str):
        return self.data.get(key)

    def set(self, key: str, value) -> None:
        with self._lock:
            self.data[key] = value
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data))
            tmp.replace(self.path)