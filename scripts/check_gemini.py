"""Check that the Gemini API key and the two chosen models work.

Usage: python scripts/check_gemini.py

Sends one tiny request to each model. The key is read from .env, sent in a
request header (never in the URL), and hidden from anything that is printed.
Model names come from GEMINI_MODEL_LITE and GEMINI_MODEL_FLASH, set either in
the environment or in .env. The exit code is non-zero if either call fails.
"""

import os
import re
import sys
import time
from pathlib import Path

import httpx
from dotenv import dotenv_values

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
PROMPT = "Reply with the single word: ok"
MAX_REQUESTS = 2
PAUSE_SECONDS = 15

DEFAULT_MODELS = {
    "GEMINI_MODEL_LITE": "gemini-3.5-flash-lite",
    "GEMINI_MODEL_FLASH": "gemini-3.8-flash",
}


def mask(text: str, key: str) -> str:
    """Hide the key, and anything else shaped like a Google API key."""
    if key:
        text = text.replace(key, "[key hidden]")
    return re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[key hidden]", text)


def model_names(settings: dict) -> list[str]:
    """The lite and flash model names; the default is used if one is not set."""
    names = []
    for variable, default in DEFAULT_MODELS.items():
        name = (settings.get(variable) or "").strip() or default
        # The name goes into the URL, so a key pasted into the wrong line must not pass.
        if not re.fullmatch(r"gemini-[a-z0-9.\-]+", name):
            raise RuntimeError(f"{variable} is not a Gemini model name")
        names.append(name)
    return names


class LimitedClient:
    """Sends a limited number of requests with a pause between them."""

    def __init__(self, http: httpx.Client, key: str, sleep=time.sleep):
        self.http = http
        self.key = key
        self.sleep = sleep
        self.sent = 0

    def send(self, method: str, path: str, **kwargs) -> tuple[httpx.Response, float]:
        if self.sent >= MAX_REQUESTS:
            raise RuntimeError(f"Request limit of {MAX_REQUESTS} reached")
        if self.sent:
            self.sleep(PAUSE_SECONDS)
        self.sent += 1
        started = time.perf_counter()
        response = self.http.request(
            method, BASE_URL + path, headers={"x-goog-api-key": self.key}, **kwargs
        )
        return response, time.perf_counter() - started


def error_message(response: httpx.Response, key: str) -> str:
    try:
        message = response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        message = response.text[:500]
    return f"HTTP {response.status_code}: {mask(message, key)}"


def quota_details(response: httpx.Response, key: str) -> list[str]:
    """The retry delay and the limits that were hit, from a 429 error."""
    try:
        details = response.json()["error"]["details"]
    except (ValueError, KeyError, TypeError):
        details = []
    lines = []
    for detail in details:
        kind = detail.get("@type", "")
        if kind.endswith("RetryInfo"):
            lines.append(f"retry delay: {detail.get('retryDelay')}")
        elif kind.endswith("QuotaFailure"):
            for violation in detail.get("violations", []):
                lines.append("quota: " + ", ".join(f"{k}={v}" for k, v in violation.items()))
    return [mask(line, key) for line in lines] or ["no retry delay or quota details given"]


def try_model(client: LimitedClient, name: str) -> bool:
    """Send the prompt to one model, print the result and say whether it worked."""
    body = {"contents": [{"parts": [{"text": PROMPT}]}]}
    response, seconds = client.send("POST", f"/models/{name}:generateContent", json=body)
    data = response.json() if response.status_code == 200 else {}
    candidate = (data.get("candidates") or [{}])[0]
    parts = candidate.get("content", {}).get("parts", [])
    reply = "".join(part.get("text", "") for part in parts).strip()
    worked = bool(reply)

    print(f"\n{name}")
    print(f"  worked: {'yes' if worked else 'no'}")
    print(f"  time: {seconds:.2f} s")
    if response.status_code != 200:
        print(f"  {error_message(response, client.key)}")
        if response.status_code == 429:
            for line in quota_details(response, client.key):
                print(f"  {line}")
        return False

    usage = data.get("usageMetadata", {})
    print(f"  reply: {mask(reply, client.key)!r} (finish reason: {candidate.get('finishReason')})")
    print(
        f"  tokens: prompt {usage.get('promptTokenCount', 0)}, "
        f"reply {usage.get('candidatesTokenCount', 0)}, "
        f"thinking {usage.get('thoughtsTokenCount', 0)}, "
        f"total {usage.get('totalTokenCount', 0)}"
    )
    return worked


def run(client: LimitedClient, names: list[str]) -> bool:
    """Try every model, even after a failure. True only if all of them worked."""
    results = [try_model(client, name) for name in names]
    print(f"\nRequests sent: {client.sent}")
    return all(results)


def main() -> int:
    env_file = dotenv_values(ENV_FILE)
    key = (env_file.get("GEMINI_API_KEY") or "").strip()
    if not key:
        print("GEMINI_API_KEY is empty or missing in .env")
        return 1
    # A stray space or odd character would make the HTTP library quote the key in its error.
    if not key.isascii() or not key.isprintable() or " " in key:
        print("GEMINI_API_KEY contains spaces or unusual characters; check .env")
        return 1

    sys.stdout.reconfigure(errors="replace")
    with httpx.Client(timeout=60) as http:
        try:
            names = model_names({**env_file, **os.environ})  # the environment wins
            ok = run(LimitedClient(http, key), names)
        except RuntimeError as error:
            print(mask(str(error), key))
            return 1
        except Exception as error:  # no traceback: it could include request details
            print(f"Request failed: {type(error).__name__}")
            return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
