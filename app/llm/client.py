"""The interface every model provider implements, and the errors it may raise."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    provider: str
    prompt_tokens: int
    reply_tokens: int
    thinking_tokens: int
    seconds: float  # time of the call itself, not time spent waiting for the limiter
    attempts: int


class LLMError(Exception):
    """A failed call. `retryable` says whether the same call could work later."""

    retryable = False


class RateLimited(LLMError):
    """A quota is used up. A daily one is not worth retrying until it resets."""

    def __init__(self, message: str, retry_delay: float | None = None, daily: bool = False):
        super().__init__(message)
        self.retry_delay = retry_delay  # seconds, if known
        self.daily = daily
        self.retryable = not daily


class Overloaded(LLMError):
    """The provider is too busy (HTTP 503)."""

    retryable = True


class BadRequest(LLMError):
    """The request itself is at fault, so sending it again will not help."""


class Unavailable(LLMError):
    """The provider could not be used. A timeout may pass; a wrong key will not."""

    def __init__(self, message: str, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


class LLMClient(ABC):
    @abstractmethod
    async def complete(self, prompt: str, system: str, json_schema: dict | None) -> LLMResult:
        """Make one attempt. With a schema, the reply text is JSON that follows it."""
