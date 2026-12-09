"""Offline tests: every API response here is fake."""

import httpx
import pytest

from scripts import collect

SENTENCE = "This is the text of the page and it is written for the people that are affected. "
LONG_BODY = f"<p>{SENTENCE * 50}</p>"


class FakeClock:
    """Time that only moves when something sleeps."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def make_client(handler):
    clock = FakeClock()
    http = httpx.Client(
        transport=httpx.MockTransport(handler), headers={"User-Agent": collect.USER_AGENT}
    )
    return collect.GovUkClient(http, sleep=clock.sleep, clock=clock.time), clock


def page(number, govuk_type, **changes):
    data = {
        "content_id": f"00000000-0000-0000-0000-{number:012d}",
        "document_type": govuk_type,
        "locale": "en",
        "title": f"Page {number}",
        "withdrawn_notice": {},
        "first_published_at": "2023-05-01T09:00:00.000+01:00",
        "details": {"body": LONG_BODY},
        "links": {"organisations": [{"title": "Department for Testing"}]},
    }
    data.update(changes)
    return data


def consultation_page():
    return page(
        1,
        "consultation_outcome",
        details={
            "body": LONG_BODY,
            "final_outcome_detail": "<p>The government has replied.</p>",
            "opening_date": "2025-01-10T09:00:00.000+00:00",
            "closing_date": "2025-03-07T23:59:00.000+00:00",
            "public_feedback_detail": "<p>FEEDBACK DETAIL</p>",
            "public_feedback_attachments": ["2"],
            "attachments": [
                {"id": "1", "attachment_type": "html", "title": "Main", "url": "/doc/main"},
                {"id": "2", "attachment_type": "html", "title": "Replies", "url": "/doc/replies"},
                {
                    "id": "3",
                    "attachment_type": "file",
                    "content_type": "application/pdf",
                    "title": "Scan",
                    "url": "https://assets.example/scan.pdf",
                },
                {"id": "4", "attachment_type": "html", "title": "Welsh", "url": "/doc/cy",
                 "locale": "cy"},
            ],
        },
    )  # fmt: skip


def fake_site(pages_by_type, attachments=None, requested=None):
    """pages_by_type: {govuk type: {path: page}}; attachments: {path: page}."""
    contents = dict(attachments or {})
    for pages in pages_by_type.values():
        contents.update(pages)

    def handler(request):
        path = request.url.path
        if requested is not None:
            requested.append(path)
        if path == "/api/search.json":
            pages = pages_by_type[request.url.params["filter_content_store_document_type"]]
            start = int(request.url.params["start"])
            count = int(request.url.params["count"])
            results = [{"link": link} for link in pages][start : start + count]
            return httpx.Response(200, json={"results": results, "total": len(pages)})
        content = contents.get(path.removeprefix("/api/content"))
        return httpx.Response(200, json=content) if content else httpx.Response(404)

    return handler


def one_of_each():
    return {
        "closed_consultation": {"/c/closed": page(2, "closed_consultation")},
        "consultation_outcome": {"/c/outcome": consultation_page()},
        "detailed_guide": {"/g/guide": page(3, "detailed_guide")},
    }


ATTACHMENTS = {"/doc/main": page(9, "html_publication", title="Main document",
                                 details={"body": "<p>Attachment paragraph.</p>"})}  # fmt: skip


# --- text ---


def test_text_has_title_organisations_body_and_html_attachments():
    requested = []
    client, _ = make_client(fake_site(one_of_each(), ATTACHMENTS, requested))

    text, left_out = collect.build_text(client, consultation_page())

    assert text.startswith("Page 1\nPublished by: Department for Testing\n")
    assert "written for the people" in text
    assert "The government has replied." in text
    assert "Main document\nAttachment paragraph." in text
    assert requested == ["/api/content/doc/main"]  # feedback, PDF and Welsh never fetched
    assert "FEEDBACK DETAIL" not in text
    assert [note.split(":")[0] for note in left_out] == [
        "public feedback",
        "PDF",
        "not English or not on GOV.UK",
    ]


def test_metadata_dates_are_not_added_to_the_text():
    client, _ = make_client(fake_site(one_of_each(), ATTACHMENTS))

    text, _ = collect.build_text(client, consultation_page())

    assert "2025" not in text
    assert "March" not in text


def test_html_to_text_keeps_a_sentence_on_one_line():
    html = """<p>Replies are due
        <a href="#">by <strong>Friday</strong></a>.</p><script>x()</script>
        <table><tr><td>Sole</td><td>2.5t</td></tr></table>"""

    assert collect.html_to_text(html) == "Replies are due by Friday.\nSole 2.5t"


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"withdrawn_notice": {"explanation": "Old"}}, "withdrawn"),
        ({"locale": "cy"}, "not English"),
        ({"details": {"body": "<p>Mae hwn yn destun Cymraeg ac nid Saesneg. </p>" * 40}},
         "not English"),
        ({"details": {"body": "<p>Short.</p>"}}, "too short"),
    ],
)  # fmt: skip
def test_unwanted_pages_are_skipped(changes, reason):
    client, _ = make_client(fake_site({}))

    with pytest.raises(collect.Skip, match=reason):
        collect.build_text(client, page(1, "detailed_guide", **changes))


def test_third_party_copyright_is_reported_but_crown_copyright_is_not():
    text = "© Crown copyright 2025\nMap © Ordnance Survey\nThird party material is excluded."

    assert collect.copyright_notices(text) == [
        "Map © Ordnance Survey",
        "Third party material is excluded.",
    ]


def page_with_attachment(sentences, **attachment):
    details = {"body": f"<p>{SENTENCE * sentences}</p>", "attachments": [attachment]}
    if attachment.pop("feedback", False):
        details["public_feedback_attachments"] = [attachment["id"]]
    return page(1, "detailed_guide", details=details)


PDF = {"id": "7", "attachment_type": "file", "content_type": "application/pdf", "title": "Full"}


def test_thin_page_with_a_pdf_is_skipped():
    client, _ = make_client(fake_site({}))

    with pytest.raises(collect.Skip, match="thin page, content is in PDF"):
        collect.build_text(client, page_with_attachment(25, **PDF))


@pytest.mark.parametrize(
    "thin_but_wanted",
    [
        page_with_attachment(25, **{**PDF, "content_type": "text/csv"}),  # not a PDF
        page_with_attachment(25, **PDF, feedback=True),  # the PDF is only public feedback
        page_with_attachment(50, **PDF),  # long enough on its own
    ],
)
def test_other_pages_are_kept(thin_but_wanted):
    client, _ = make_client(fake_site({}))

    collect.build_text(client, thin_but_wanted)


def test_zero_width_characters_and_cta_marker_are_removed():
    dirty = "Title\ufeff\n\nPlease \u200b\u200breply \u200b now.\n$CTA\nEnd $CTA of page\n"

    assert collect.clean_text(dirty) == "Title\n\nPlease reply now.\nEnd of page\n"


def test_collected_text_and_manifest_are_clean(tmp_path):
    site = one_of_each()
    site["detailed_guide"]["/g/guide"] = page(
        3,
        "detailed_guide",
        title="Page\u200b 3 ",
        details={"body": LONG_BODY + "<p>$CTA</p><p>A\u200bB</p>"},
        links={"organisations": [{"title": "Department for Testing "}, {"title": " Agency"}]},
    )
    client, _ = make_client(fake_site(site, ATTACHMENTS))

    collect.collect(client, 1, tmp_path)

    row = collect.read_csv(tmp_path / "manifest.csv")[2]
    text = (tmp_path / "raw" / f"{row['id']}.txt").read_text(encoding="utf-8")
    assert row["title"] == "Page 3"
    assert row["departments"] == "Department for Testing; Agency"
    assert text.startswith("Page 3\nPublished by: Department for Testing; Agency\n\n")
    assert text.endswith("\nAB\n")
    assert "$CTA" not in text and "\u200b" not in text
    assert int(row["char_count"]) == len(text)


# --- trimming ---


def make_collection(folder, per_type=6, reverse=False):
    (folder / "raw").mkdir(parents=True)
    rows = []
    for document_type in collect.TYPES.values():
        for number in range(per_type):
            row = dict.fromkeys(collect.MANIFEST_FIELDS, "")
            row.update(id=f"{document_type}-{number}", document_type=document_type)
            rows.append(row)
            (folder / "raw" / f"{row['id']}.txt").write_text("text", encoding="utf-8")
    if reverse:
        rows.reverse()
    collect.write_csv(folder / "manifest.csv", collect.MANIFEST_FIELDS, rows)


COUNTS = {"consultation": 4, "consultation_outcome": 3, "guidance": 2}


def kept_ids(folder):
    return {row["id"] for row in collect.read_csv(folder / "manifest.csv")}


def test_trim_keeps_the_wanted_counts_and_deletes_dropped_files(tmp_path):
    make_collection(tmp_path)

    dropped = collect.trim(tmp_path, COUNTS)

    rows = collect.read_csv(tmp_path / "manifest.csv")
    for document_type, wanted in COUNTS.items():
        assert sum(row["document_type"] == document_type for row in rows) == wanted
    assert len(dropped) == 9
    assert {path.stem for path in (tmp_path / "raw").glob("*.txt")} == kept_ids(tmp_path)


def test_trim_is_repeatable(tmp_path):
    make_collection(tmp_path / "a")
    make_collection(tmp_path / "b", reverse=True)

    collect.trim(tmp_path / "a", COUNTS)
    collect.trim(tmp_path / "b", COUNTS)

    assert kept_ids(tmp_path / "a") == kept_ids(tmp_path / "b")
    assert collect.trim(tmp_path / "a", COUNTS) == []  # running again changes nothing


def test_trim_deletes_nothing_when_a_type_is_short(tmp_path):
    make_collection(tmp_path)

    with pytest.raises(RuntimeError, match="guidance"):
        collect.trim(tmp_path, {**COUNTS, "guidance": 7})

    assert len(kept_ids(tmp_path)) == 18
    assert len(list((tmp_path / "raw").glob("*.txt"))) == 18


# --- requests ---


def test_requests_name_the_project():
    seen = []

    def handler(request):
        seen.append(request.headers["User-Agent"])
        return httpx.Response(200, json={})

    client, _ = make_client(handler)
    client.get_json("/api/content/x")

    assert "PolicyExtract" in seen[0]
    assert "https://github.com/DataStatsMohith/policyextract_mohit" in seen[0]


def test_requests_are_at_least_one_second_apart():
    client, clock = make_client(lambda request: httpx.Response(200, json={}))

    for _ in range(3):
        client.get_json("/api/content/x")

    assert clock.sleeps == [1.0, 1.0]


@pytest.mark.parametrize("status", [429, 500, 503])
def test_busy_server_is_retried_with_growing_waits(status):
    replies = [httpx.Response(status), httpx.Response(status), httpx.Response(200, json={"ok": 1})]
    client, clock = make_client(lambda request: replies.pop(0))

    assert client.get_json("/api/content/x") == {"ok": 1}
    assert clock.sleeps == [1, 2]


def test_retry_after_header_is_respected():
    replies = [httpx.Response(429, headers={"Retry-After": "30"}), httpx.Response(200, json={})]
    client, clock = make_client(lambda request: replies.pop(0))

    client.get_json("/api/content/x")

    assert clock.sleeps == [30]


@pytest.mark.parametrize(("status", "calls"), [(503, collect.MAX_ATTEMPTS), (404, 1)])
def test_gives_up(status, calls):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(status)

    client, _ = make_client(handler)

    with pytest.raises(httpx.HTTPStatusError):
        client.get_json("/api/content/x")
    assert len(seen) == calls


# --- whole run ---


def test_collect_writes_text_files_and_manifest(tmp_path):
    client, _ = make_client(fake_site(one_of_each(), ATTACHMENTS))

    added, skipped = collect.collect(client, 1, tmp_path)

    rows = collect.read_csv(tmp_path / "manifest.csv")
    assert list(rows[0]) == collect.MANIFEST_FIELDS
    assert [r["document_type"] for r in rows] == ["consultation", "consultation_outcome", "guidance"]
    assert (rows[1]["opening_date"], rows[1]["closing_date"]) == ("2025-01-10", "2025-03-07")
    assert rows[2]["closing_date"] == ""
    for row in rows:
        text = (tmp_path / "raw" / f"{row['id']}.txt").read_bytes().decode("utf-8")
        assert len(text) == int(row["char_count"])
    assert len(added) == 3
    assert skipped == []


def test_second_run_keeps_what_is_there(tmp_path):
    site = one_of_each()
    client, _ = make_client(fake_site(site, ATTACHMENTS))
    collect.collect(client, 1, tmp_path)
    first = collect.read_csv(tmp_path / "manifest.csv")

    site["detailed_guide"]["/g/newer"] = page(4, "detailed_guide")
    client, _ = make_client(fake_site(site, ATTACHMENTS))
    added, _ = collect.collect(client, 2, tmp_path)

    assert [row["url"] for row, _, _ in added] == ["https://www.gov.uk/g/newer"]
    assert collect.read_csv(tmp_path / "manifest.csv")[:3] == first


def test_skipped_and_failed_pages_are_recorded(tmp_path):
    site = one_of_each()
    site["detailed_guide"] = {
        "/g/missing": None,
        "/g/withdrawn": page(5, "detailed_guide", withdrawn_notice={"explanation": "Old"}),
        "/g/early": page(6, "detailed_guide", first_published_at="2019-02-01T00:00:00Z"),
        "/g/guide": page(3, "detailed_guide"),
    }
    client, _ = make_client(fake_site(site, ATTACHMENTS))

    added, skipped = collect.collect(client, 2, tmp_path)  # 2 wanted, so all are tried

    assert len(added) == 3
    reasons = {url.removeprefix("https://www.gov.uk"): reason for url, reason in skipped}
    assert reasons["/g/missing"].startswith("request failed")
    assert reasons["/g/withdrawn"] == "withdrawn"
    assert reasons["/g/early"] == "first published outside range (2019-02-01)"
    log = collect.read_csv(tmp_path / "skipped.csv")
    assert {(row["url"], row["reason"]) for row in log} == set(skipped)
    assert {row["document_type"] for row in log} == {"guidance"}


def test_sample_is_the_same_whatever_order_the_api_uses():
    links = [f"/g/{n}" for n in range(30)]

    def sample(order):
        pages = {link: None for link in order}
        client, _ = make_client(fake_site({"detailed_guide": pages}))
        return collect.sample_paths(client, "detailed_guide")

    first = sample(links)
    assert sample(links[::-1]) == first
    assert sorted(first) == sorted(links)
    assert first != sorted(links)


def test_sample_reads_every_search_page_and_asks_for_the_date_range(monkeypatch):
    monkeypatch.setattr(collect, "SEARCH_PAGE_SIZE", 2)
    seen = []

    def handler(request):
        seen.append(request.url.params)
        start = int(request.url.params["start"])
        results = [{"link": f"/g/{n}"} for n in range(5)][start : start + 2]
        return httpx.Response(200, json={"results": results, "total": 5})

    client, _ = make_client(handler)

    assert len(collect.sample_paths(client, "detailed_guide")) == 5
    assert [params["start"] for params in seen] == ["0", "2", "4"]
    assert seen[0]["filter_first_published_at"] == "from:2021-01-01,to:2026-12-31"


@pytest.mark.parametrize(("extra", "allowed"), [(0, True), (1, False)])
def test_length_limit(extra, allowed):
    client, _ = make_client(fake_site({}))
    header = len("Page 1\nPublished by: Department for Testing\n\n") + len("\n")
    body = ("the " * collect.MAX_CHARS)[: collect.MAX_CHARS - header - 1 + extra] + "x"
    long_page = page(1, "detailed_guide", details={"body": f"<p>{body}</p>"})

    if allowed:
        assert len(collect.build_text(client, long_page)[0]) == collect.MAX_CHARS
    else:
        with pytest.raises(collect.Skip, match="too long"):
            collect.build_text(client, long_page)


def test_filter_that_finds_nothing_is_an_error(tmp_path):
    client, _ = make_client(fake_site({"closed_consultation": {}}))

    with pytest.raises(RuntimeError, match="closed_consultation"):
        collect.collect(client, 1, tmp_path)
