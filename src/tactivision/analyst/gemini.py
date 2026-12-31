"""The one place that talks to the Gemini API (REST ``generateContent``).

Provider response bodies are never passed on to callers or logs.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request

from tactivision.analyst import config

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
MAX_RESPONSE_BYTES = 2_000_000
log = logging.getLogger(__name__)


class ProviderError(Exception):
    """A failed provider call, with the HTTP status this server should answer with."""

    def __init__(self, message: str, status: int = 502) -> None:
        super().__init__(message)
        self.status = status


def generate(body: dict) -> dict:
    key = config.api_key()
    if not key:
        raise ProviderError("GEMINI_API_KEY is not set on the server.", 503)
    request = urllib.request.Request(
        f"{API_BASE}/models/{config.model()}:generateContent",
        data=json.dumps(body).encode("utf-8"),
        # A header, not the query string, so the key cannot land in URL logs.
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=config.timeout_seconds()) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        log.warning("Gemini request failed with HTTP %s", exc.code)
        if exc.code == 429:
            raise ProviderError("Gemini's rate limit was reached. Try again later.", 429) from None
        if exc.code in (400, 401, 403, 404):
            raise ProviderError(
                f"Gemini rejected the request (HTTP {exc.code}). Check the API key and model."
            ) from None
        raise ProviderError(f"Gemini is unavailable (HTTP {exc.code}).") from None
    except TimeoutError:
        raise ProviderError("Gemini did not answer in time.", 504) from None
    except (urllib.error.URLError, OSError) as exc:
        if isinstance(getattr(exc, "reason", None), TimeoutError):
            raise ProviderError("Gemini did not answer in time.", 504) from None
        raise ProviderError("Could not reach Gemini.") from None
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ProviderError("Gemini's response was too large.")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ProviderError("Gemini sent a response that could not be read.") from None
    if not isinstance(payload, dict):
        raise ProviderError("Gemini sent a response that could not be read.")
    return payload


def used_tokens(payload: dict) -> int:
    usage = payload.get("usageMetadata")
    total = usage.get("totalTokenCount") if isinstance(usage, dict) else None
    return total if isinstance(total, int) else 0


def parts_of(payload: dict) -> tuple[dict, list[dict]]:
    """The model turn and its parts, or a ProviderError if there is no usable one."""
    try:
        candidate = payload["candidates"][0]
        reason = candidate.get("finishReason", "STOP")
        if reason == "MAX_TOKENS":
            raise ProviderError("Gemini's answer was cut off by the output token limit.")
        if reason != "STOP":
            raise ProviderError("Gemini did not return an answer for this question.")
        content = candidate["content"]
        parts = content["parts"]
        if not parts or not all(isinstance(p, dict) for p in parts):
            raise ValueError
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        raise ProviderError("Gemini sent a response with no answer in it.") from None
    return content, parts


def text_of(parts: list[dict]) -> str:
    return "\n".join(
        p["text"] for p in parts if isinstance(p.get("text"), str) and not p.get("thought")
    ).strip()
