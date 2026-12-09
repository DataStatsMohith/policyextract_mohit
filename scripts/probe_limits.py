"""Measure the free-tier limits of the two Gemini models.

Usage: python scripts/probe_limits.py

Sends tiny requests, one model at a time, about one every 4 seconds, and stops a
model at its first 429. Nothing is retried. A slow model is sent fewer than 15
requests a minute, because each request waits for the one before it.

Running this uses up part of your daily quota, possibly all of it.

A summary without the key is saved to data/limits_probe.json.
"""

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so this also works as "python scripts/probe_limits.py"

from scripts.check_gemini import (  # noqa: E402
    BASE_URL,
    ENV_FILE,
    PROMPT,
    error_message,
    mask,
    model_names,
    quota_details,
)

OUTPUT_FILE = ROOT / "data" / "limits_probe.json"
MAX_PER_MODEL = 20
MAX_TOTAL = 40
SECONDS_BETWEEN_REQUESTS = 4.0
LOW_THINKING = {"thinkingConfig": {"thinkingLevel": "low"}}
# Early in the run, so they happen even if the limit is small.
LOW_THINKING_REQUESTS = (3, 4)

TOKEN_FIELDS = {
    "prompt": "promptTokenCount",
    "reply": "candidatesTokenCount",
    "thinking": "thoughtsTokenCount",
    "total": "totalTokenCount",
}


class Prober:
    """Sends paced requests and counts them against the total cap."""

    def __init__(self, http: httpx.Client, key: str, sleep=time.sleep, clock=time.monotonic):
        self.http = http
        self.key = key
        self.sleep = sleep
        self.clock = clock
        self.sent = 0
        self.last_start = None

    def generate(self, model: str, low_thinking: bool) -> tuple[httpx.Response, float]:
        if self.last_start is not None:
            wait = SECONDS_BETWEEN_REQUESTS - (self.clock() - self.last_start)
            if wait > 0:
                self.sleep(wait)
        self.last_start = self.clock()
        self.sent += 1
        body = {"contents": [{"parts": [{"text": PROMPT}]}]}
        if low_thinking:
            body["generationConfig"] = LOW_THINKING
        response = self.http.post(
            f"{BASE_URL}/models/{model}:generateContent",
            headers={"x-goog-api-key": self.key},
            json=body,
        )
        return response, self.clock() - self.last_start


def limits_hit(response: httpx.Response) -> list[dict]:
    """Which quotas a 429 reports. Only the fields that identify the limit are kept."""
    try:
        details = response.json()["error"]["details"]
    except (ValueError, KeyError, TypeError):
        return []
    limits = []
    for detail in details:
        for violation in detail.get("violations", []):
            name = f"{violation.get('quotaId', '')} {violation.get('quotaMetric', '')}".lower()
            period = "day" if "perday" in name else "minute" if "perminute" in name else "unknown"
            unit = "tokens" if "token" in name else "requests"
            limits.append(
                {
                    "kind": f"{unit} per {period}",
                    "quota_id": violation.get("quotaId"),
                    "value": violation.get("quotaValue"),
                }
            )
    return limits


def retry_delay(response: httpx.Response) -> str | None:
    try:
        details = response.json()["error"]["details"]
    except (ValueError, KeyError, TypeError):
        return None
    return next((d["retryDelay"] for d in details if "retryDelay" in d), None)


def timing(records: list[dict]) -> dict:
    if not records:
        return {"requests": 0, "average_seconds": None, "slowest_seconds": None,
                "average_thinking_tokens": None}  # fmt: skip
    return {
        "requests": len(records),
        "average_seconds": round(sum(r["seconds"] for r in records) / len(records), 2),
        "slowest_seconds": round(max(r["seconds"] for r in records), 2),
        "average_thinking_tokens": round(sum(r["thinking"] for r in records) / len(records), 1),
    }


def probe_model(prober: Prober, model: str, compare_thinking: bool) -> dict:
    accepted, limits, delay = [], [], None
    stopped, rejected = "reached the request cap", None
    sent = 0

    while sent < MAX_PER_MODEL and prober.sent < MAX_TOTAL:
        low = compare_thinking and rejected is None and sent + 1 in LOW_THINKING_REQUESTS
        sent += 1
        try:
            response, seconds = prober.generate(model, low)
        except httpx.HTTPError as error:
            stopped = f"request failed: {type(error).__name__}"
            break

        if response.status_code == 200:
            usage = response.json().get("usageMetadata", {})
            record = {name: usage.get(field, 0) for name, field in TOKEN_FIELDS.items()}
            record.update(seconds=seconds, low_thinking=low)
            accepted.append(record)
            print(f"  {sent:2}: ok in {seconds:.2f} s, thinking {record['thinking']}"
                  f"{' (low setting)' if low else ''}")  # fmt: skip
            continue

        print(f"  {sent:2}: {error_message(response, prober.key)}")
        if low and response.status_code == 400:
            rejected = "the API did not accept the setting"  # carry on without it
            continue
        stopped = f"HTTP {response.status_code}"
        if response.status_code == 429:
            for line in quota_details(response, prober.key):
                print(f"      {line}")
            limits, delay = limits_hit(response), retry_delay(response)
        break

    result = {
        "model": model,
        "requests_sent": sent,
        "accepted": len(accepted),
        "stopped_because": stopped,
        "hit_429": stopped == "HTTP 429",
        "limits_hit": limits,
        "retry_delay": delay,
        **{k: v for k, v in timing(accepted).items() if k.endswith("seconds")},
        "tokens": {name: sum(r[name] for r in accepted) for name in TOKEN_FIELDS},
    }
    if compare_thinking:
        result["thinking_comparison"] = {
            "default": timing([r for r in accepted if not r["low_thinking"]]),
            "low": timing([r for r in accepted if r["low_thinking"]]),
            "problem": rejected,
        }
    return result


def print_result(result: dict) -> None:
    print(f"\n{result['model']}")
    when = "before the first 429" if result["hit_429"] else "no 429"
    print(f"  accepted: {result['accepted']} of {result['requests_sent']} sent ({when})")
    print(f"  stopped because: {result['stopped_because']}")
    kinds = ", ".join(f"{x['kind']} (limit {x['value']})" for x in result["limits_hit"])
    unknown = "not stated" if result["hit_429"] else "none"
    print(f"  limit hit: {kinds or unknown}")
    print(f"  retry delay: {result['retry_delay']}")
    print(f"  average time: {result['average_seconds']} s, slowest: {result['slowest_seconds']} s")
    print("  tokens: " + ", ".join(f"{k} {v}" for k, v in result["tokens"].items()))
    for name, group in result.get("thinking_comparison", {}).items():
        if name != "problem":
            print(f"  {name} thinking: {group['requests']} requests, average "
                  f"{group['average_seconds']} s, {group['average_thinking_tokens']} thinking tokens")  # fmt: skip
        elif group:
            print(f"  low thinking: {group}")
    print()


def save(path: Path, results: list[dict], key: str) -> None:
    summary = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "max_per_model": MAX_PER_MODEL,
        "max_total": MAX_TOTAL,
        "seconds_between_requests": SECONDS_BETWEEN_REQUESTS,
        "models": results,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(mask(json.dumps(summary, indent=2), key) + "\n", encoding="utf-8")


def run(prober: Prober, models: list[str], output: Path) -> list[dict]:
    """Probe the models in order: Flash-Lite first, then Flash."""
    results = []
    for model in models:
        print(f"Probing {model}")
        results.append(probe_model(prober, model, compare_thinking="lite" not in model))
        print_result(results[-1])
        save(output, results, prober.key)  # kept even if the next model is interrupted
    return results


def main() -> int:
    env_file = dotenv_values(ENV_FILE)  # read only
    key = (env_file.get("GEMINI_API_KEY") or "").strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        print("GEMINI_API_KEY is missing from .env or contains unusual characters")
        return 1

    sys.stdout.reconfigure(errors="replace", line_buffering=True)
    with httpx.Client(timeout=120) as http:
        try:
            run(Prober(http, key), model_names({**env_file, **os.environ}), OUTPUT_FILE)
        except Exception as error:  # no traceback: it could include request details
            print(f"Probe failed: {type(error).__name__}")
            return 1
    print(f"Summary saved to {OUTPUT_FILE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
