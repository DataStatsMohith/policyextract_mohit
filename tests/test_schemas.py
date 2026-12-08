from datetime import date

import pytest
from pydantic import ValidationError

from app.schemas import Deadline, PolicyExtraction, Proposal


def valid_data() -> dict:
    """A fresh, fully valid example that each test can change."""
    return {
        "title": "Consultation on electric vehicle charging",
        "document_type": "consultation",
        "departments": ["Department for Transport"],
        "opening_date": "2025-01-10",
        "closing_date": "2025-03-07",
        "deadlines": [
            {
                "description": "Responses due",
                "due_date": "2025-03-07",
                "evidence": "Responses must be received by 7 March 2025.",
            }
        ],
        "key_proposals": [
            {
                "summary": "Require clear pricing at chargepoints",
                "evidence": "We propose that operators display prices clearly.",
            }
        ],
        "who_is_affected": ["Chargepoint operators", "Drivers"],
        "geographic_scope": ["England", "Wales"],
    }


def assert_rejected(data: dict, field: str) -> None:
    """Check that the data fails, and that it fails on the expected field."""
    with pytest.raises(ValidationError) as error:
        PolicyExtraction.model_validate(data)
    assert [e["loc"][0] for e in error.value.errors()] == [field]


def test_valid_example():
    result = PolicyExtraction.model_validate(valid_data())

    assert result.opening_date == date(2025, 1, 10)
    assert result.deadlines[0].due_date == date(2025, 3, 7)


def test_optional_lists_default_to_empty_and_dates_can_be_none():
    result = PolicyExtraction(
        title="Guidance on recycling",
        document_type="guidance",
        departments=["Defra"],
        opening_date=None,
        closing_date=None,
    )

    assert result.deadlines == []
    assert result.key_proposals == []
    assert result.who_is_affected == []
    assert result.geographic_scope == []


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("title", ""),
        ("title", "   "),
        ("document_type", "press_release"),
        ("departments", []),
        ("departments", [""]),
        ("opening_date", "next Tuesday"),
        ("closing_date", "2025-02-30"),
        ("geographic_scope", ["France"]),
    ],
)
def test_bad_field_value_is_rejected(field, bad_value):
    data = valid_data()
    data[field] = bad_value

    assert_rejected(data, field)


@pytest.mark.parametrize(
    "field",
    ["title", "document_type", "departments", "opening_date", "closing_date"],
)
def test_missing_required_field_is_rejected(field):
    data = valid_data()
    del data[field]

    assert_rejected(data, field)


def test_seven_proposals_are_allowed():
    data = valid_data()
    data["key_proposals"] = data["key_proposals"] * 7

    assert len(PolicyExtraction.model_validate(data).key_proposals) == 7


def test_eight_proposals_are_rejected():
    data = valid_data()
    data["key_proposals"] = data["key_proposals"] * 8

    assert_rejected(data, "key_proposals")


@pytest.mark.parametrize("evidence", ["", "   "])
def test_deadline_needs_evidence(evidence):
    with pytest.raises(ValidationError, match="evidence"):
        Deadline(description="Responses due", due_date="2025-03-07", evidence=evidence)


@pytest.mark.parametrize("evidence", ["", "   "])
def test_proposal_needs_evidence(evidence):
    with pytest.raises(ValidationError, match="evidence"):
        Proposal(summary="Clear pricing", evidence=evidence)


def test_closing_before_opening_is_rejected():
    data = valid_data()
    data["closing_date"] = "2025-01-09"

    with pytest.raises(ValidationError, match="closing_date cannot be before opening_date"):
        PolicyExtraction.model_validate(data)


def test_closing_on_opening_day_is_allowed():
    data = valid_data()
    data["closing_date"] = data["opening_date"]

    PolicyExtraction.model_validate(data)


def test_unknown_fields_are_rejected():
    # One misspelled or extra field in each of the three models.
    data = valid_data()
    data["keyProposals"] = []
    data["deadlines"][0]["note"] = "extra"
    data["key_proposals"][0]["note"] = "extra"

    with pytest.raises(ValidationError) as error:
        PolicyExtraction.model_validate(data)

    assert {(e["type"], e["loc"]) for e in error.value.errors()} == {
        ("extra_forbidden", ("keyProposals",)),
        ("extra_forbidden", ("deadlines", 0, "note")),
        ("extra_forbidden", ("key_proposals", 0, "note")),
    }
