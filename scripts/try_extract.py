"""Extract one tuning document with Flash-Lite and print the result.

Usage: python scripts/try_extract.py [--id DOCUMENT_ID]

Sends at most 3 requests, and refuses any document outside the tuning set.
"""

import argparse
import asyncio
import csv
import os
import sys
from pathlib import Path

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so this also works as "python scripts/try_extract.py"

from app.config import gemini_settings  # noqa: E402
from app.extractor import ExtractionResult, Extractor  # noqa: E402
from app.llm.client import LLMClient, LLMError, LLMResult  # noqa: E402
from app.llm.gemini import GeminiProvider  # noqa: E402
from app.llm.limiter import RateLimiter  # noqa: E402

DATA_DIR = ROOT / "data"
MAX_REQUESTS = 3


class RequestCapReached(Exception):
    pass


class CappedClient(LLMClient):
    """Stops after a fixed number of requests, whatever the retry logic wants."""

    def __init__(self, client: LLMClient, limit: int = MAX_REQUESTS):
        self.client = client
        self.limit = limit
        self.sent = 0

    async def complete(self, prompt: str, system: str, json_schema: dict | None) -> LLMResult:
        if self.sent >= self.limit:
            raise RequestCapReached(f"Stopped: the limit of {self.limit} requests was reached")
        self.sent += 1
        try:
            reply = await self.client.complete(prompt, system, json_schema)
        except LLMError as error:
            print(f"request {self.sent}: {type(error).__name__}: {error}")
            raise
        print(f"request {self.sent}: reply in {reply.seconds:.2f} s")
        return reply


def read_csv(name: str) -> list[dict]:
    with (DATA_DIR / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def choose_document(wanted: str | None) -> dict:
    """The asked-for tuning document, or else the first tuning consultation."""
    tuning = {row["id"] for row in read_csv("split.csv") if row["split"] == "tuning"}
    if wanted and wanted not in tuning:
        raise SystemExit("That document is not in the tuning set")
    rows = sorted(read_csv("manifest.csv"), key=lambda row: row["id"])
    return next(
        row
        for row in rows
        if row["id"] == wanted
        or (not wanted and row["id"] in tuning and row["document_type"] == "consultation")
    )


def print_result(result: ExtractionResult) -> None:
    print(f"\nsuccess: {result.success}")
    if result.data:
        print(result.data.model_dump_json(indent=2))
    for error in result.errors:
        print(f"reason: {error}")
    print(
        f"\nmodel: {result.model}\n"
        f"attempts: {result.attempts}, retries: {result.retries}, "
        f"validation retries: {result.validation_retries}\n"
        f"tokens: prompt {result.prompt_tokens}, reply {result.reply_tokens}, "
        f"thinking {result.thinking_tokens}\n"
        f"time: {result.seconds:.2f} s"
    )


async def run(key: str, env: dict, document: str) -> ExtractionResult:
    settings = gemini_settings(env)
    limiter = RateLimiter(settings.limits, settings.usage_file)
    async with httpx.AsyncClient() as http:
        provider = GeminiProvider(
            key, settings.lite_model, limiter, http, settings.thinking_level
        )
        return await Extractor(CappedClient(provider)).extract(document)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract one tuning document.")
    parser.add_argument("--id", help="a document id from the tuning set")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")

    row = choose_document(args.id)
    document = (DATA_DIR / "raw" / f"{row['id']}.txt").read_text(encoding="utf-8")
    print(f"{row['title']}\n{row['id']}  {row['document_type']}  {len(document)} characters")
    print(f"metadata for reference: opening {row['opening_date']}, closing {row['closing_date']}\n")

    env = {**dotenv_values(ROOT / ".env"), **os.environ}
    try:
        result = asyncio.run(run((env.get("GEMINI_API_KEY") or "").strip(), env, document))
    except (LLMError, RequestCapReached, ValueError) as error:
        print(f"No result: {type(error).__name__}: {error}")
        return 1
    print_result(result)
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
