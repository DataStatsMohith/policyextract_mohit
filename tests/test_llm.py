"""Offline tests: fake HTTP replies, fake clock, no real key and no waiting."""

import asyncio
import json
import logging
import traceback
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from app.config import ModelLimits, gemini_settings
from app.llm.client import BadRequest, Overloaded, RateLimited, Unavailable
from app.llm.gemini import GeminiProvider
from app.llm.limiter import RateLimiter, seconds_until_reset

FAKE_KEY = "AIza" + "x" * 35
MODEL = "gemini-3.5-flash-lite"
SCHEMA = {"type": "object", "properties": {"title": {"type": "string"}}}


class FakeClock:
    def __init__(self, now="2026-12-09T20:00:00+00:00"):  # midday Pacific
        self.start = datetime.fromisoformat(now)
        self.elapsed = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.elapsed

    def now(self):
        return self.start + timedelta(seconds=self.elapsed)

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.elapsed += seconds


def make_limiter(tmp_path, clock=None, rpm=15, tpm=250_000, rpd=500):
    limits = {MODEL: ModelLimits(rpm, tpm, rpd)}
    return RateLimiter(limits, tmp_path / "usage.json", clock or FakeClock())


def ok_reply(text='{"title": "A"}', finish="STOP"):
    return httpx.Response(
        200,
        json={
            "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": finish}],
            "usageMetadata": {
                "promptTokenCount": 40,
                "candidatesTokenCount": 6,
                "thoughtsTokenCount": 3,
            },
        },
    )


def error_reply(status, message="Something went wrong", details=()):
    error = {"message": message, "details": list(details)}
    return httpx.Response(status, json={"error": error})


def quota(quota_id, delay="37s"):
    return [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaId": quota_id}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay},
    ]  # fmt: skip


def complete(tmp_path, reply, schema=SCHEMA, thinking=None, limiter=None, key=FAKE_KEY):
    """Make one call against a fake reply. Returns (result, requests sent)."""
    requests = []

    def handler(request):
        requests.append(request)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def call():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            provider = GeminiProvider(
                key, MODEL, limiter or make_limiter(tmp_path), http, thinking_level=thinking
            )
            return await provider.complete("the prompt", "the system text", schema)

    return asyncio.run(call()), requests


# --- the provider ---


def test_success(tmp_path):
    result, requests = complete(tmp_path, ok_reply())

    assert (result.text, result.model, result.provider) == ('{"title": "A"}', MODEL, "gemini")
    assert (result.prompt_tokens, result.reply_tokens, result.thinking_tokens) == (40, 6, 3)
    assert result.attempts == 1
    assert len(requests) == 1


def test_request_shape(tmp_path):
    _, [request] = complete(tmp_path, ok_reply(), thinking="low")
    body = json.loads(request.content)

    assert request.url.path.endswith(f"/models/{MODEL}:generateContent")
    assert request.headers["x-goog-api-key"] == FAKE_KEY
    assert FAKE_KEY not in str(request.url)
    assert body["systemInstruction"]["parts"][0]["text"] == "the system text"
    assert body["contents"][0]["parts"][0]["text"] == "the prompt"
    assert body["generationConfig"] == {
        "responseMimeType": "application/json",
        "responseJsonSchema": SCHEMA,
        "thinkingConfig": {"thinkingLevel": "LOW"},
    }
    assert request.extensions["timeout"]["read"] == 120


def test_no_schema_and_no_thinking_setting_send_an_empty_config(tmp_path):
    _, [request] = complete(tmp_path, ok_reply(), schema=None)

    assert json.loads(request.content)["generationConfig"] == {}


def test_per_minute_429_is_retryable_and_gives_the_delay(tmp_path):
    reply = error_reply(429, details=quota("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"))

    with pytest.raises(RateLimited) as error:
        complete(tmp_path, reply)

    assert (error.value.daily, error.value.retryable, error.value.retry_delay) == (False, True, 37.0)


def test_daily_429_is_not_retryable_and_blocks_later_calls(tmp_path):
    limiter = make_limiter(tmp_path)
    reply = error_reply(429, details=quota("GenerateRequestsPerDayPerProjectPerModel-FreeTier"))

    with pytest.raises(RateLimited) as error:
        complete(tmp_path, reply, limiter=limiter)

    assert (error.value.daily, error.value.retryable) == (True, False)
    assert error.value.retry_delay == 12 * 3600  # until midnight Pacific, not Google's 37 s
    with pytest.raises(RateLimited, match="Daily limit"):
        asyncio.run(limiter.acquire(MODEL, 1))


@pytest.mark.parametrize(
    ("reply", "error_type", "retryable"),
    [
        (error_reply(503), Overloaded, True),
        (error_reply(400), BadRequest, False),
        (error_reply(401), Unavailable, False),
        (error_reply(404), Unavailable, False),
        (error_reply(500), Unavailable, True),
        (httpx.ReadTimeout("slow"), Unavailable, True),
        (httpx.Response(200, text="not json"), Unavailable, True),
        (ok_reply(text=""), Unavailable, True),
        (ok_reply(finish="MAX_TOKENS"), BadRequest, False),
        (httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}), BadRequest, False),
    ],
)
def test_failures(tmp_path, reply, error_type, retryable):
    with pytest.raises(error_type) as error:
        complete(tmp_path, reply)

    assert error.value.retryable is retryable


def test_a_failed_call_is_not_retried_but_still_counts(tmp_path):
    limiter = make_limiter(tmp_path)

    with pytest.raises(Overloaded):
        complete(tmp_path, error_reply(503), limiter=limiter)

    assert limiter.used_today(MODEL) == 1


@pytest.mark.parametrize(
    "reply",
    [
        ok_reply(),
        error_reply(400, message=f"Bad key {FAKE_KEY}"),
        error_reply(429, message=f"Quota for {FAKE_KEY}"),
        httpx.ConnectError(f"could not send {FAKE_KEY}"),
    ],
)
def test_key_and_prompt_never_appear_in_output(tmp_path, capsys, caplog, reply):
    caplog.set_level(logging.DEBUG)
    try:
        result, _ = complete(tmp_path, reply)
        shown = repr(result)
    except Exception as error:
        shown = "".join(traceback.format_exception(error))

    output = shown + caplog.text + "".join(capsys.readouterr())
    assert FAKE_KEY not in output
    assert "the prompt" not in caplog.text and "the system text" not in caplog.text


def test_a_malformed_key_is_refused_without_quoting_it(tmp_path):
    with pytest.raises(ValueError) as error:
        complete(tmp_path, ok_reply(), key=FAKE_KEY + "\n")

    assert FAKE_KEY not in str(error.value)


def test_unknown_thinking_level_is_refused(tmp_path):
    with pytest.raises(ValueError, match="thinking_level"):
        complete(tmp_path, ok_reply(), thinking="lots")


# --- the limiter ---


def acquire(limiter, times=1, tokens=10):
    async def run():
        return [await limiter.acquire(MODEL, tokens) for _ in range(times)]

    return asyncio.run(run())


def test_requests_per_minute_makes_the_next_call_wait(tmp_path):
    clock = FakeClock()
    limiter = make_limiter(tmp_path, clock, rpm=3)

    acquire(limiter, 3)
    assert clock.sleeps == []

    clock.elapsed = 20
    acquire(limiter)
    assert clock.sleeps == [40]


def test_never_more_than_the_limit_in_any_minute(tmp_path):
    limiter = make_limiter(tmp_path, rpm=5)

    times = [r.at for r in acquire(limiter, 17)]

    assert all(later - earlier >= 60 for earlier, later in zip(times, times[5:]))


def test_calls_made_at_the_same_time_share_the_limit(tmp_path):
    limiter = make_limiter(tmp_path, rpm=2)

    async def run():
        return await asyncio.gather(*(limiter.acquire(MODEL, 1) for _ in range(5)))

    assert sorted(r.at for r in asyncio.run(run())) == [0, 0, 60, 60, 120]


def test_tokens_per_minute_makes_the_next_call_wait(tmp_path):
    clock = FakeClock()
    limiter = make_limiter(tmp_path, clock, tpm=1000)

    acquire(limiter, 2, tokens=400)
    acquire(limiter, tokens=400)

    assert clock.sleeps == [60]


def test_real_token_count_replaces_the_estimate(tmp_path):
    limiter = make_limiter(tmp_path)

    complete(tmp_path, ok_reply(), limiter=limiter)

    assert [r.tokens for r in limiter._windows[MODEL]] == [40]


def test_a_request_too_big_for_any_minute_is_refused(tmp_path):
    with pytest.raises(BadRequest, match="per-minute limit"):
        acquire(make_limiter(tmp_path, tpm=100), tokens=101)


def test_daily_counter_survives_a_restart(tmp_path):
    acquire(make_limiter(tmp_path, rpd=3), 2)

    restarted = make_limiter(tmp_path, rpd=3)
    assert restarted.used_today(MODEL) == 2

    acquire(restarted)
    with pytest.raises(RateLimited) as error:
        acquire(restarted)
    assert error.value.daily


def test_no_call_is_sent_when_the_day_is_used_up(tmp_path):
    limiter = make_limiter(tmp_path, rpd=1)
    acquire(limiter)

    with pytest.raises(RateLimited):
        _, requests = complete(tmp_path, httpx.ConnectError("must not be called"), limiter=limiter)


def test_daily_counter_resets_at_midnight_pacific_not_utc(tmp_path):
    clock = FakeClock("2026-12-09T23:59:00+00:00")  # 15:59 Pacific
    limiter = make_limiter(tmp_path, clock, rpd=1)
    acquire(limiter)

    clock.elapsed = 2 * 3600  # past midnight UTC, still the same day in Pacific
    with pytest.raises(RateLimited):
        acquire(limiter)

    clock.elapsed = 8 * 3600 + 120  # just past midnight Pacific
    acquire(limiter)
    assert limiter.used_today(MODEL) == 1


@pytest.mark.parametrize(
    ("now", "hours"),
    [
        ("2026-12-09T08:00:00+00:00", 24),  # winter, exactly midnight Pacific
        ("2027-03-14T08:00:00+00:00", 23),  # clocks go forward that day
        ("2026-11-01T07:00:00+00:00", 25),  # clocks go back that day
    ],
)
def test_seconds_until_reset(now, hours):
    assert seconds_until_reset(datetime.fromisoformat(now).astimezone(timezone.utc)) == hours * 3600


# --- settings ---


def test_default_limits():
    settings = gemini_settings({})

    assert settings.limits == {
        "gemini-3.5-flash-lite": ModelLimits(15, 250_000, 500),
        "gemini-3.8-flash": ModelLimits(5, 250_000, 20),
    }
    assert settings.thinking_level is None


def test_limits_come_from_the_environment():
    settings = gemini_settings(
        {"GEMINI_MODEL_FLASH": "gemini-9-flash", "GEMINI_FLASH_RPD": "50",
         "GEMINI_THINKING_LEVEL": "Low"}
    )  # fmt: skip

    assert settings.limits["gemini-9-flash"] == ModelLimits(5, 250_000, 50)
    assert settings.thinking_level == "low"
    with pytest.raises(ValueError, match="GEMINI_LITE_RPM"):
        gemini_settings({"GEMINI_LITE_RPM": "0"})
