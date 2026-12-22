"""
Gemini REST API client with deterministic JSON composition and safe fallback.

Uses Python's standard library (urllib.request) so there is zero external SDK
version drift. Reads GEMINI_API_KEY (or GOOGLE_API_KEY) and optional
GEMINI_MODEL from environment variables.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Optional
from urllib import error as urlerror
from urllib import request as urlrequest


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_TIMEOUT_SECONDS = 18


class GeminiClientError(RuntimeError):
    """Raised when the Gemini API call fails or returns invalid JSON."""


class GeminiClient:
    """Thin deterministic wrapper around Google's Gemini generateContent REST API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = GEMINI_TIMEOUT_SECONDS,
    ) -> None:
        self.api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()
        self.model = (
            model
            or os.environ.get("GEMINI_MODEL")
            or DEFAULT_GEMINI_MODEL
        ).strip()
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_output_tokens: int = 900,
    ) -> dict[str, Any]:
        """Call Gemini with temperature=0 and JSON mime type, returning parsed dict."""
        if not self.api_key:
            raise GeminiClientError("GEMINI_API_KEY is not configured")

        generation_config: dict[str, Any] = {
            "temperature": 0.0,
            "topP": 1.0,
            "maxOutputTokens": max_output_tokens,
            "responseMimeType": "application/json",
        }

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            req = urlrequest.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urlrequest.urlopen(req, timeout=self.timeout) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                break
            except urlerror.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="ignore")[:300]
                except Exception:
                    pass
                last_exc = GeminiClientError(f"Gemini HTTP {exc.code}: {err_body}")
                if exc.code in {429, 500, 503} and attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise last_exc from exc
            except Exception as exc:
                last_exc = GeminiClientError(f"Gemini request failed: {exc}")
                if attempt < 2:
                    time.sleep(1.0)
                    continue
                raise last_exc from exc
        else:
            raise last_exc or GeminiClientError("Gemini request failed")

        try:
            text = raw["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise GeminiClientError(f"Unexpected Gemini response structure: {raw}") from exc

        return _extract_json_object(text)


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse JSON object from model text, tolerating markdown fences if present."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            raise GeminiClientError(f"Invalid JSON from Gemini: {exc}") from exc

    raise GeminiClientError("Could not extract JSON object from Gemini output")
