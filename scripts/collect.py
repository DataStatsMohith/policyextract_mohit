"""Collect GOV.UK consultation and guidance pages as plain text.

Content is published under the Open Government Licence v3.0.

Usage: python scripts/collect.py --per-type 40
       python scripts/collect.py --trim

Pages are picked at random, with a fixed seed, from those first published in
2021 to 2026. The same seed gives the same order as long as GOV.UK's list of
pages has not changed; the manifest is the record of what was actually used.

--per-type is the total wanted for each type. Documents already listed in the
manifest are kept, so running again with a bigger number only adds new ones.

--trim cuts the collection down to the final counts, choosing at random with
the same seed, and deletes the text files of the documents it drops.
"""

import argparse
import csv
import random
import re
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from uuid import UUID

import httpx
from bs4 import BeautifulSoup, NavigableString

BASE_URL = "https://www.gov.uk"
USER_AGENT = "PolicyExtract/0.1 (+https://github.com/DataStatsMohith/policyextract_mohit)"

MIN_SECONDS_BETWEEN_REQUESTS = 1.0
MAX_ATTEMPTS = 5
MIN_CHARS = 1500  # shorter pages usually keep their real content in a PDF
THIN_PDF_CHARS = 3000  # below this, a page that also has a PDF is only a summary
MAX_CHARS = 60_000
SEARCH_PAGE_SIZE = 1000

SEED = 42
PUBLISHED_FROM = date(2021, 1, 1)
PUBLISHED_TO = date(2026, 12, 31)

# how many documents of each type the finished collection holds
FINAL_COUNTS = {"consultation": 35, "consultation_outcome": 35, "guidance": 30}

# zero-width characters, and a layout marker GOV.UK sometimes leaves in a page
UNWANTED = re.compile(r"[\u200b-\u200f\u2060\ufeff]|\$CTA\b")

# GOV.UK document type -> the document_type used in our schema
TYPES = {
    "closed_consultation": "consultation",
    "consultation_outcome": "consultation_outcome",
    "detailed_guide": "guidance",
}

MANIFEST_FIELDS = [
    "id",
    "url",
    "document_type",
    "title",
    "departments",
    "first_published",
    "opening_date",
    "closing_date",
    "char_count",
    "fetched_at",
]

SKIPPED_FIELDS = ["url", "document_type", "reason"]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

BLOCK_TAGS = [
    "address", "blockquote", "br", "caption", "dd", "div", "dt", "figcaption",
    "figure", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ol", "p", "pre",
    "section", "table", "tr", "ul",
]  # fmt: skip

COMMON_ENGLISH_WORDS = {"the", "and", "of", "is", "for", "that", "are", "be", "with", "this", "you"}


class Skip(Exception):
    """A page that should not be collected. The message says why."""


class GovUkClient:
    """GET requests with a rate limit and retries."""

    def __init__(self, http: httpx.Client, sleep=time.sleep, clock=time.monotonic):
        self.http = http
        self.sleep = sleep
        self.clock = clock
        self.last_request = None

    def get_json(self, path: str, params: dict | None = None) -> dict:
        for attempt in range(MAX_ATTEMPTS):
            self._wait_for_turn()
            last_attempt = attempt == MAX_ATTEMPTS - 1
            retry_after = 0
            try:
                response = self.http.get(BASE_URL + path, params=params)
            except httpx.TransportError:
                if last_attempt:
                    raise
            else:
                busy = response.status_code == 429 or response.status_code >= 500
                if not busy or last_attempt:
                    response.raise_for_status()
                    return response.json()
                header = response.headers.get("Retry-After", "")
                retry_after = int(header) if header.isdigit() else 0
            self.sleep(max(2**attempt, retry_after))  # 1, 2, 4, 8 seconds

    def _wait_for_turn(self) -> None:
        if self.last_request is not None:
            wait = MIN_SECONDS_BETWEEN_REQUESTS - (self.clock() - self.last_request)
            if wait > 0:
                self.sleep(wait)
        self.last_request = self.clock()


def html_to_text(html: str) -> str:
    """Plain text with one line per paragraph, so quotes stay in one piece."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    for string in soup.find_all(string=True):
        if type(string) is NavigableString:  # leave comments alone
            string.replace_with(re.sub(r"\s+", " ", string))
    for tag in soup(BLOCK_TAGS):
        tag.insert_before("\n")
        tag.append("\n")
    for cell in soup(["td", "th"]):
        cell.append(" ")
    lines = (" ".join(line.split()) for line in soup.get_text().split("\n"))
    return "\n".join(line for line in lines if line)


def clean_line(line: str) -> str:
    return " ".join(UNWANTED.sub("", line).split())


def clean_text(text: str) -> str:
    """Remove unwanted characters, keeping the blank lines between sections."""
    pairs = ((line, clean_line(line)) for line in text.split("\n"))
    return "\n".join(cleaned for line, cleaned in pairs if cleaned or not line)


def body_html(value) -> str:
    """A body is either an HTML string or a list of the same content in formats."""
    if isinstance(value, list):
        value = next((v["content"] for v in value if v.get("content_type") == "text/html"), "")
    return value or ""


def looks_english(text: str) -> bool:
    """A rough check for translations that are not labelled as another language."""
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isascii() for c in letters) / len(letters) < 0.7:
        return False
    words = re.findall(r"[a-z']+", text.lower())
    if len(words) < 100:  # too little to judge, for example a small table
        return True
    return sum(word in COMMON_ENGLISH_WORDS for word in words) / len(words) >= 0.05


def check_page(page: dict) -> None:
    if page.get("withdrawn_notice"):
        raise Skip("withdrawn")
    if page.get("locale") != "en":
        raise Skip(f"not English (locale {page.get('locale')})")


def organisation_names(page: dict) -> list[str]:
    links = page.get("links", {})
    organisations = links.get("primary_publishing_organisation", []) + links.get("organisations", [])
    names = (clean_line(org["title"]) for org in organisations)
    return list(dict.fromkeys(names))  # unique, in order


def attachment_text(client: GovUkClient, details: dict) -> tuple[list[str], list[str]]:
    """Text of the HTML attachments, and a note for each attachment left out."""
    feedback_ids = set(details.get("public_feedback_attachments") or [])
    sections, left_out = [], []
    for attachment in details.get("attachments") or []:
        name = attachment.get("title", "untitled")
        url = attachment.get("url", "")
        if attachment.get("id") in feedback_ids:
            left_out.append(f"public feedback: {name}")
        elif attachment.get("attachment_type") != "html":
            kind = attachment.get("content_type") or attachment.get("attachment_type")
            left_out.append(f"{'PDF' if kind == 'application/pdf' else kind}: {name}")
        elif attachment.get("locale") not in (None, "", "en") or not url.startswith("/"):
            left_out.append(f"not English or not on GOV.UK: {name}")
        else:
            page = client.get_json("/api/content" + url)
            try:
                check_page(page)
                text = html_to_text(body_html(page.get("details", {}).get("body")))
                if not looks_english(text):
                    raise Skip("not English")
            except Skip as reason:
                left_out.append(f"{reason}: {name}")
            else:
                sections.append(f"{page.get('title', name)}\n{text}")
    return sections, left_out


def build_text(client: GovUkClient, page: dict) -> tuple[str, list[str]]:
    """Title, organisations, body and HTML attachments.

    Opening and closing dates from the metadata are deliberately not added: they
    are the answers the extraction is later scored against.
    """
    check_page(page)
    details = page.get("details", {})
    body = "\n".join(
        html_to_text(body_html(details.get(key))) for key in ("body", "final_outcome_detail")
    ).strip()
    if not looks_english(body):
        raise Skip("not English (page body)")

    attachments, left_out = attachment_text(client, details)
    header = f"{page['title']}\nPublished by: {'; '.join(organisation_names(page))}"
    text = clean_text("\n\n".join(part for part in [header, body, *attachments] if part) + "\n")

    has_pdf = any(note.startswith("PDF:") for note in left_out)  # not public feedback
    if len(text) < MIN_CHARS:
        raise Skip(f"too short ({len(text)} characters{', content is in PDF' if has_pdf else ''})")
    if has_pdf and len(text) < THIN_PDF_CHARS:
        raise Skip(f"thin page, content is in PDF ({len(text)} characters)")
    if len(text) > MAX_CHARS:
        raise Skip(f"too long ({len(text)} characters)")
    return text, left_out


def copyright_notices(text: str) -> list[str]:
    """Lines mentioning copyright held by someone other than the Crown."""
    notices = []
    for line in text.splitlines():
        rest = re.sub(r"(©\s*)?(uk\s+)?crown copyright|©\s*crown", "", line, flags=re.IGNORECASE)
        if re.search(r"©|copyright|third[- ]party material", rest, flags=re.IGNORECASE):
            notices.append(line[:300])
    return notices


def metadata_date(value: str | None) -> str:
    """'2025-03-07T23:59:00.000+00:00' -> '2025-03-07'; empty if missing."""
    return date.fromisoformat(value[:10]).isoformat() if value else ""


def first_published(page: dict) -> str:
    value = page.get("details", {}).get("first_public_at") or page.get("first_published_at")
    return metadata_date(value)


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, fields: list[str], rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sample_paths(client: GovUkClient, govuk_type: str) -> list[str]:
    """Every page path of one type in the date range, shuffled with a fixed seed."""
    paths, start = set(), 0
    while True:
        found = client.get_json(
            "/api/search.json",
            params={
                "filter_content_store_document_type": govuk_type,
                "filter_first_published_at": f"from:{PUBLISHED_FROM},to:{PUBLISHED_TO}",
                "order": "public_timestamp",
                "fields": "link",
                "count": SEARCH_PAGE_SIZE,
                "start": start,
            },
        )
        # A misspelled filter value returns nothing rather than an error.
        if start == 0 and not found["results"]:
            raise RuntimeError(f"Search found nothing for type {govuk_type!r}")
        paths.update(result["link"] for result in found["results"])
        start += SEARCH_PAGE_SIZE
        if start >= found["total"]:
            break
    ordered = sorted(paths)  # so the API's ordering cannot change the sample
    random.Random(SEED).shuffle(ordered)
    return ordered


def collect(client: GovUkClient, per_type: int, data_dir: Path) -> tuple[list, list]:
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.csv"
    rows = read_csv(manifest_path)
    skipped_path = data_dir / "skipped.csv"
    skip_log = {row["url"]: row for row in read_csv(skipped_path)}
    added, skipped = [], []

    def skip(url: str, document_type: str, reason: str) -> None:
        skipped.append((url, reason))
        skip_log[url] = {"url": url, "document_type": document_type, "reason": reason}
        write_csv(skipped_path, SKIPPED_FIELDS, skip_log.values())

    for govuk_type, document_type in TYPES.items():
        have = sum(row["document_type"] == document_type for row in rows)
        if have >= per_type:
            continue
        tried = 0
        for path in sample_paths(client, govuk_type):
            if have >= per_type or tried >= per_type * 10 + 30:
                break
            url = BASE_URL + path
            if any(row["url"] == url for row in rows):
                continue
            tried += 1
            try:
                if not path.startswith("/"):
                    raise Skip("not a GOV.UK page")
                page = client.get_json("/api/content" + path)
                if page.get("document_type") != govuk_type:
                    raise Skip(f"type is now {page.get('document_type')}")
                published = first_published(page)
                if not PUBLISHED_FROM.isoformat() <= published <= PUBLISHED_TO.isoformat():
                    raise Skip(f"first published outside range ({published or 'no date'})")
                text, left_out = build_text(client, page)
                doc_id = str(UUID(page["content_id"]))  # safe to use as a file name
                if any(row["id"] == doc_id for row in rows):
                    raise Skip("already collected")
            except Skip as reason:
                skip(url, document_type, str(reason))
                continue
            except httpx.HTTPError as error:
                skip(url, document_type, f"request failed: {error}".splitlines()[0])
                continue

            (raw_dir / f"{doc_id}.txt").write_text(text, encoding="utf-8", newline="\n")
            details = page.get("details", {})
            row = {
                "id": doc_id,
                "url": url,
                "document_type": document_type,
                "title": clean_line(page["title"]),
                "departments": "; ".join(organisation_names(page)),
                "first_published": published,
                "opening_date": metadata_date(details.get("opening_date")),
                "closing_date": metadata_date(details.get("closing_date")),
                "char_count": len(text),
                "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            rows.append(row)
            write_csv(manifest_path, MANIFEST_FIELDS, rows)  # saved as we go
            added.append((row, left_out, copyright_notices(text)))
            have += 1
        if have < per_type:
            print(f"Warning: only {have} of {per_type} found for {govuk_type}")

    return added, skipped


def trim(data_dir: Path, counts: dict[str, int] = FINAL_COUNTS) -> list[dict]:
    """Keep a random, repeatable choice of each type and delete the rest."""
    manifest_path = data_dir / "manifest.csv"
    rows = read_csv(manifest_path)
    keep = set()
    for document_type, wanted in counts.items():
        ids = sorted(row["id"] for row in rows if row["document_type"] == document_type)
        if len(ids) < wanted:  # checked before anything is deleted
            raise RuntimeError(f"Only {len(ids)} of {wanted} {document_type} documents")
        keep.update(random.Random(SEED).sample(ids, wanted))

    dropped = [row for row in rows if row["id"] not in keep]
    write_csv(manifest_path, MANIFEST_FIELDS, [row for row in rows if row["id"] in keep])
    for row in dropped:
        (data_dir / "raw" / f"{row['id']}.txt").unlink(missing_ok=True)
    return dropped


def print_report(added: list, skipped: list) -> None:
    print(f"\nCollected {len(added)} documents")
    for row, left_out, notices in added:
        print(f"\n[{row['document_type']}] {row['char_count']} characters  {row['id']}")
        print(f"  {row['title']}\n  {row['url']}")
        for note in left_out:
            print(f"  left out - {note}")
        for notice in notices:
            print(f"  COPYRIGHT NOTICE - {notice}")
    print(f"\nSkipped {len(skipped)} pages")
    for url, reason in skipped:
        print(f"  {reason}: {url}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect GOV.UK documents.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--per-type", type=int, help="collect this many documents per type")
    action.add_argument("--trim", action="store_true", help="cut down to the final counts")
    args = parser.parse_args()
    if args.per_type is not None and args.per_type < 1:
        parser.error("--per-type must be at least 1")
    sys.stdout.reconfigure(errors="replace")  # some titles do not fit the Windows console

    if args.trim:
        dropped = trim(DATA_DIR)
        print(f"Dropped {len(dropped)} documents")
        for row in dropped:
            print(f"  [{row['document_type']}] {row['title']}")
        return

    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30) as http:
        print_report(*collect(GovUkClient(http), args.per_type, DATA_DIR))


if __name__ == "__main__":
    main()
