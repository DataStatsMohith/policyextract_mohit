"""Offline tests: no real key and no network."""

import httpx
import pytest

from scripts import check_gemini as check

FAKE_KEY = "AIza" + "x" * 35

MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
OK_REPLY = {
    "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 1, "totalTokenCount": 9},
}


def run_with(replies):
    """Run the check against fake replies; return the result and what was sent."""
    requests, pauses = [], []

    def handler(request):
        requests.append(request)
        return replies[len(requests) - 1]

    http = httpx.Client(transport=httpx.MockTransport(handler))
    ok = check.run(check.LimitedClient(http, FAKE_KEY, sleep=pauses.append), MODELS)
    return ok, requests, pauses


def test_default_model_names():
    assert check.model_names({}) == MODELS
    assert check.model_names({"GEMINI_MODEL_LITE": "", "GEMINI_MODEL_FLASH": " "}) == MODELS


def test_model_names_can_be_changed():
    settings = {"GEMINI_MODEL_LITE": "gemini-9-flash-lite", "GEMINI_MODEL_FLASH": "gemini-9-flash"}

    assert check.model_names(settings) == ["gemini-9-flash-lite", "gemini-9-flash"]


def test_a_key_in_a_model_setting_is_refused_without_printing_it():
    with pytest.raises(RuntimeError) as error:
        check.model_names({"GEMINI_MODEL_LITE": FAKE_KEY})

    assert FAKE_KEY not in str(error.value)


def test_key_is_masked():
    other_key = "AIza" + "y" * 35

    masked = check.mask(f"bad key {FAKE_KEY} or {other_key}", FAKE_KEY)

    assert masked == "bad key [key hidden] or [key hidden]"
    assert check.mask("key=plain-secret", "plain-secret") == "key=[key hidden]"


def test_two_requests_with_a_pause_and_the_key_only_in_the_header(capsys):
    ok, requests, pauses = run_with([httpx.Response(200, json=OK_REPLY)] * 2)

    assert ok
    assert [r.url.path.split("/")[-1] for r in requests] == [f"{m}:generateContent" for m in MODELS]
    assert pauses == [15]
    for request in requests:
        assert FAKE_KEY not in str(request.url)
        assert request.headers["x-goog-api-key"] == FAKE_KEY
    assert "tokens: prompt 8, reply 1, thinking 0, total 9" in capsys.readouterr().out


@pytest.mark.parametrize("failing", [0, 1])
def test_one_failure_fails_the_run_but_both_models_are_tried(failing):
    replies = [httpx.Response(200, json=OK_REPLY)] * 2
    replies[failing] = httpx.Response(404, json={"error": {"message": "gone"}})

    ok, requests, _ = run_with(replies)

    assert not ok
    assert len(requests) == 2


def test_429_prints_retry_delay_and_quota_without_the_key(capsys):
    error = {
        "message": f"Quota exceeded for {FAKE_KEY}",
        "details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
             "violations": [{"quotaId": "RequestsPerDay", "quotaValue": "20"}]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"},
        ],
    }  # fmt: skip
    ok, _, _ = run_with([httpx.Response(429, json={"error": error})] * 2)

    output = capsys.readouterr().out
    assert not ok
    assert "HTTP 429: Quota exceeded for [key hidden]" in output
    assert "quota: quotaId=RequestsPerDay, quotaValue=20" in output
    assert "retry delay: 37s" in output
    assert FAKE_KEY not in output


def test_no_more_than_two_requests():
    http = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200)))
    client = check.LimitedClient(http, FAKE_KEY, sleep=lambda seconds: None)
    for _ in range(check.MAX_REQUESTS):
        client.send("POST", "/models/x:generateContent")

    with pytest.raises(RuntimeError, match="limit"):
        client.send("POST", "/models/x:generateContent")
