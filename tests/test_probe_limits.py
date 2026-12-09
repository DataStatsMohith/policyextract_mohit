"""Offline tests: fake replies, fake clock, no real key."""

import json

import httpx
import pytest

from scripts import probe_limits as probe

FAKE_KEY = "AIza" + "x" * 35
LITE, FLASH = "gemini-3.5-flash-lite", "gemini-3.8-flash"


def ok(thinking=0):
    usage = {"promptTokenCount": 7, "candidatesTokenCount": 1, "thoughtsTokenCount": thinking,
             "totalTokenCount": 8 + thinking}  # fmt: skip
    return httpx.Response(200, json={"usageMetadata": usage})


def too_many(quota_id="GenerateRequestsPerMinutePerProjectPerModel-FreeTier", value="5"):
    details = [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaId": quota_id, "quotaValue": value, "subject": "project:123"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"},
    ]  # fmt: skip
    error = {"message": f"Quota exceeded for {FAKE_KEY}", "details": details}
    return httpx.Response(429, json={"error": error})


class Fake:
    """A fake API and clock. `reply(number, model, body)` decides each answer."""

    def __init__(self, reply=lambda number, model, body: ok(), seconds=1.0):
        self.now, self.starts, self.requests = 0.0, [], []
        self.reply, self.seconds = reply, seconds
        http = httpx.Client(transport=httpx.MockTransport(self.handle))
        self.prober = probe.Prober(http, FAKE_KEY, sleep=self.sleep, clock=lambda: self.now)

    def sleep(self, seconds):
        self.now += seconds

    def handle(self, request):
        model = request.url.path.split("/")[-1].split(":")[0]
        body = json.loads(request.content)
        self.requests.append((model, body, request))
        self.starts.append(self.now)
        self.now += self.seconds
        return self.reply(len(self.requests), model, body)


def run(fake, tmp_path):
    return probe.run(fake.prober, [LITE, FLASH], tmp_path / "limits.json")


def test_caps_pace_and_order(tmp_path):
    fake = Fake()

    results = run(fake, tmp_path)

    assert [m for m, _, _ in fake.requests] == [LITE] * 20 + [FLASH] * 20
    assert {later - earlier for earlier, later in zip(fake.starts, fake.starts[1:])} == {4.0}
    assert [r["accepted"] for r in results] == [20, 20]
    assert results[0]["stopped_because"] == "reached the request cap"


def test_total_cap_covers_all_models(tmp_path):
    fake = Fake()

    probe.run(fake.prober, [LITE, FLASH, LITE], tmp_path / "limits.json")

    assert len(fake.requests) == probe.MAX_TOTAL


def test_slow_requests_get_no_extra_pause(tmp_path):
    fake = Fake(seconds=27.0)

    run(fake, tmp_path)

    assert fake.starts[1] - fake.starts[0] == 27.0


def test_first_429_stops_that_model_and_the_next_one_still_runs(tmp_path):
    fake = Fake(lambda number, model, body: too_many() if number == 6 else ok())

    lite, flash = run(fake, tmp_path)

    assert (lite["requests_sent"], lite["accepted"], lite["hit_429"]) == (6, 5, True)
    assert lite["retry_delay"] == "37s"
    assert lite["limits_hit"] == [
        {"kind": "requests per minute", "value": "5",
         "quota_id": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}
    ]  # fmt: skip
    assert flash["accepted"] == 20


@pytest.mark.parametrize(
    ("quota_id", "kind"),
    [
        ("GenerateRequestsPerDayPerProjectPerModel-FreeTier", "requests per day"),
        ("GenerateContentInputTokensPerModelPerMinute-FreeTier", "tokens per minute"),
        ("SomethingElse", "requests per unknown"),
    ],
)
def test_kind_of_limit(quota_id, kind):
    assert probe.limits_hit(too_many(quota_id))[0]["kind"] == kind


@pytest.mark.parametrize("status", [404, 500, 503])
def test_other_errors_stop_the_model_without_a_retry(tmp_path, status):
    fake = Fake(lambda number, model, body: httpx.Response(status) if model == LITE else ok())

    lite, _ = run(fake, tmp_path)

    assert lite["requests_sent"] == 1
    assert lite["stopped_because"] == f"HTTP {status}"


def test_flash_compares_low_thinking_on_two_requests(tmp_path):
    fake = Fake(lambda number, model, body: ok(20 if "generationConfig" in body else 80))

    lite, flash = run(fake, tmp_path)

    low = [i for i, (_, body, _) in enumerate(fake.requests, 1) if "generationConfig" in body]
    assert low == [23, 24]  # Flash's 3rd and 4th
    assert "thinking_comparison" not in lite
    assert flash["thinking_comparison"]["low"]["requests"] == 2
    assert flash["thinking_comparison"]["low"]["average_thinking_tokens"] == 20
    assert flash["thinking_comparison"]["default"]["average_thinking_tokens"] == 80
    assert flash["tokens"]["thinking"] == 18 * 80 + 2 * 20


def test_rejected_thinking_setting_is_noted_and_not_sent_again(tmp_path):
    fake = Fake(
        lambda number, model, body: httpx.Response(400) if "generationConfig" in body else ok()
    )

    _, flash = run(fake, tmp_path)

    assert sum("generationConfig" in body for _, body, _ in fake.requests) == 1
    assert (flash["requests_sent"], flash["accepted"]) == (20, 19)
    assert flash["thinking_comparison"]["problem"] == "the API did not accept the setting"


def test_key_is_never_printed_or_saved(tmp_path, capsys):
    fake = Fake(lambda number, model, body: too_many())

    run(fake, tmp_path)

    saved = (tmp_path / "limits.json").read_text(encoding="utf-8")
    assert FAKE_KEY not in saved + capsys.readouterr().out
    assert "project:123" not in saved
    assert len(json.loads(saved)["models"]) == 2
    for _, _, request in fake.requests:
        assert FAKE_KEY not in str(request.url)
