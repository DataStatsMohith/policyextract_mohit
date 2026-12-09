"""Gemini through the generateContent REST endpoint. One attempt per call.

The API key travels only in the x-goog-api-key header. Neither the key nor the
prompt is ever logged.
"""

import json
import logging
import re

import httpx

from app.llm.client import (
    BadRequest,
    LLMClient,
    LLMError,
    LLMResult,
    Overloaded,
    RateLimited,
    Unavailable,
)
from app.llm.limiter import RateLimiter, seconds_until_reset

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
TIMEOUT_SECONDS = 120
THINKING_LEVELS = ("minimal", "low", "medium", "high")  # not every model takes all
MAX_ERROR_CHARS = 300  # Google's message can quote the request back

logger = logging.getLogger(__name__)


def estimate_tokens(*texts: str) -> int:
    """A deliberately high guess (about 3 characters a token, where 4 is usual)."""
    return sum(len(text) for text in texts) // 3 + 1


class GeminiProvider(LLMClient):
    def __init__(
        self,
        api_key: str,
        model: str,
        limiter: RateLimiter,
        http: httpx.AsyncClient,
        thinking_level: str | None = None,
    ):
        # A stray space or newline would make the HTTP library quote the key in its error.
        if not api_key or not api_key.isascii() or not api_key.isprintable() or " " in api_key:
            raise ValueError("The Gemini API key is empty or contains unusual characters")
        if thinking_level not in (None, *THINKING_LEVELS):
            raise ValueError(f"thinking_level must be one of {', '.join(THINKING_LEVELS)}")
        self._api_key = api_key
        self.model = model
        self.limiter = limiter
        self.http = http
        self.thinking_level = thinking_level

    async def complete(self, prompt: str, system: str, json_schema: dict | None) -> LLMResult:
        body = self._body(prompt, system, json_schema)
        schema_text = json.dumps(json_schema) if json_schema else ""
        reservation = await self.limiter.acquire(
            self.model, estimate_tokens(prompt, system, schema_text)
        )

        started = self.limiter.clock.monotonic()
        try:
            response = await self.http.post(
                f"{BASE_URL}/models/{self.model}:generateContent",
                headers={"x-goog-api-key": self._api_key},
                json=body,
                timeout=TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as error:
            # "from None": the original error carries the request and its headers.
            raise self._logged(Unavailable(f"Request failed: {type(error).__name__}")) from None
        seconds = self.limiter.clock.monotonic() - started

        if response.status_code != 200:
            raise self._logged(self._error(response))
        result = self._result(response, seconds)
        reservation.tokens = result.prompt_tokens  # replace the guess with the real count
        logger.info(
            "%s ok in %.2f s, tokens: %d prompt, %d reply, %d thinking",
            self.model, seconds, result.prompt_tokens, result.reply_tokens, result.thinking_tokens,
        )  # fmt: skip
        return result

    def _body(self, prompt: str, system: str, json_schema: dict | None) -> dict:
        config = {}
        if json_schema is not None:
            config["responseMimeType"] = "application/json"
            config["responseJsonSchema"] = json_schema
        if self.thinking_level:
            config["thinkingConfig"] = {"thinkingLevel": self.thinking_level.upper()}
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": config,
        }

    def _result(self, response: httpx.Response, seconds: float) -> LLMResult:
        try:
            data = response.json()
            if data.get("promptFeedback", {}).get("blockReason"):
                raise self._logged(BadRequest("Gemini blocked the prompt"))
            candidate = data["candidates"][0]
            reason = candidate.get("finishReason")
            parts = candidate.get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            usage = data.get("usageMetadata", {})
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise self._logged(Unavailable("Gemini sent a reply that could not be read")) from None

        if reason not in (None, "STOP"):  # cut off or filtered: the JSON cannot be trusted
            raise self._logged(BadRequest(f"Gemini stopped early: {reason}"))
        if not text:
            raise self._logged(Unavailable("Gemini sent an empty reply"))
        return LLMResult(
            text=text,
            model=self.model,
            provider="gemini",
            prompt_tokens=usage.get("promptTokenCount", 0),
            reply_tokens=usage.get("candidatesTokenCount", 0),
            thinking_tokens=usage.get("thoughtsTokenCount", 0),
            seconds=seconds,
            attempts=1,
        )

    def _error(self, response: httpx.Response) -> LLMError:
        try:
            error = response.json()["error"]
            message, details = error.get("message", ""), error.get("details", [])
        except (ValueError, KeyError, TypeError, AttributeError):
            message, details = "", []
        status = response.status_code
        text = f"HTTP {status}: {self._mask(message)[:MAX_ERROR_CHARS]}"

        if status == 429:
            daily = any(
                "perday" in violation.get("quotaId", "").lower()
                for detail in details
                for violation in detail.get("violations", [])
            )
            if daily:
                self.limiter.mark_daily_used_up(self.model)
                return RateLimited(text, seconds_until_reset(self.limiter.clock.now()), daily=True)
            delay = next((d["retryDelay"] for d in details if "retryDelay" in d), "")
            found = re.fullmatch(r"(\d+(?:\.\d+)?)s", delay)
            return RateLimited(text, float(found.group(1)) if found else None)
        if status == 503:
            return Overloaded(text)
        if status in (401, 403, 404):  # wrong key, no access, or no such model
            return Unavailable(text, retryable=False)
        if status == 408 or status >= 500:
            return Unavailable(text)
        return BadRequest(text)

    def _mask(self, text: str) -> str:
        text = text.replace(self._api_key, "[key hidden]")
        return re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[key hidden]", text)

    def _logged(self, error: LLMError) -> LLMError:
        # Only the type and status: the message may quote parts of the prompt.
        status = str(error).split(":")[0] if str(error).startswith("HTTP ") else ""
        logger.warning("%s failed: %s %s", self.model, type(error).__name__, status)
        return error
