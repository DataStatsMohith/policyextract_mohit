"""Keeps calls inside each model's limits, before they are sent.

Per minute: a sliding 60 second window, held in memory.
Per day: a counter in a JSON file, so it survives restarts. It resets at midnight
Pacific time, which is when Google resets daily quotas.

Meant for one process. Two processes sharing the file could both take the last
request of the day.
"""

import asyncio
import json
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from datetime import time as clock_time
from pathlib import Path
from zoneinfo import ZoneInfo

from app.config import ModelLimits
from app.llm.client import BadRequest, RateLimited

PACIFIC = ZoneInfo("America/Los_Angeles")
WINDOW_SECONDS = 60.0


class Clock:
    """Real time. Tests pass in a fake with the same three methods."""

    def monotonic(self) -> float:
        return time.monotonic()

    def now(self) -> datetime:
        return datetime.now(timezone.utc)

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


@dataclass
class Reservation:
    at: float
    tokens: int


def seconds_until_reset(now: datetime) -> float:
    tomorrow = now.astimezone(PACIFIC).date() + timedelta(days=1)
    midnight = datetime.combine(tomorrow, clock_time(0), tzinfo=PACIFIC)
    # Subtract in UTC, so the days when the clocks change come out right.
    return (midnight.astimezone(timezone.utc) - now.astimezone(timezone.utc)).total_seconds()


class RateLimiter:
    def __init__(
        self, limits: dict[str, ModelLimits], usage_file: Path, clock: Clock | None = None
    ):
        self.limits = limits
        self.usage_file = usage_file
        self.clock = clock or Clock()
        self._windows: dict[str, deque[Reservation]] = defaultdict(deque)
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def acquire(self, model: str, tokens: int) -> Reservation:
        """Wait until a call of about `tokens` input tokens is allowed, and count it."""
        limits = self.limits[model]  # an unknown model is an error, never unlimited
        if tokens > limits.tpm:
            raise BadRequest(f"About {tokens} tokens is over the per-minute limit of {limits.tpm}")

        async with self._locks[model]:  # one caller at a time takes the next slot
            window = self._windows[model]
            while True:
                used = self.used_today(model)
                if used >= limits.rpd:
                    raise RateLimited(
                        f"Daily limit of {limits.rpd} requests used up for {model}",
                        retry_delay=seconds_until_reset(self.clock.now()),
                        daily=True,
                    )
                now = self.clock.monotonic()
                while window and now - window[0].at >= WINDOW_SECONDS:
                    window.popleft()
                if len(window) < limits.rpm and sum(r.tokens for r in window) + tokens <= limits.tpm:
                    break
                await self.clock.sleep(window[0].at + WINDOW_SECONDS - now)

            self._save(model, used + 1)
            reservation = Reservation(now, tokens)
            window.append(reservation)
            return reservation

    def used_today(self, model: str) -> int:
        return self._read()["requests"].get(model, 0)

    def mark_daily_used_up(self, model: str) -> None:
        """For when the provider says the day's quota is gone before our count does."""
        self._save(model, max(self.used_today(model), self.limits[model].rpd))

    def _today(self) -> str:
        return self.clock.now().astimezone(PACIFIC).date().isoformat()

    def _read(self) -> dict:
        today = self._today()
        if self.usage_file.exists():
            usage = json.loads(self.usage_file.read_text(encoding="utf-8"))
            if usage["date"] == today:
                return usage
        return {"date": today, "requests": {}}

    def _save(self, model: str, count: int) -> None:
        usage = self._read()
        usage["requests"][model] = count
        self.usage_file.parent.mkdir(parents=True, exist_ok=True)
        # Write a copy and swap it in, so a crash cannot leave half a file.
        temporary = self.usage_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(usage), encoding="utf-8")
        os.replace(temporary, self.usage_file)
