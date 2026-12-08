"""The shape of the data extracted from one policy document."""

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

# Surrounding spaces are removed first, so a string of only spaces counts as empty.
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

DocumentType = Literal["consultation", "consultation_outcome", "guidance"]
Nation = Literal["England", "Scotland", "Wales", "Northern Ireland"]


class Deadline(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str
    due_date: date
    evidence: NonEmptyStr  # quote copied from the source document


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    evidence: NonEmptyStr  # quote copied from the source document


class PolicyExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: NonEmptyStr
    document_type: DocumentType
    departments: list[NonEmptyStr] = Field(min_length=1)
    # No default: the value must be given, even if it is None.
    opening_date: date | None
    closing_date: date | None
    deadlines: list[Deadline] = Field(default_factory=list)
    key_proposals: list[Proposal] = Field(default_factory=list, max_length=7)
    who_is_affected: list[str] = Field(default_factory=list)
    geographic_scope: list[Nation] = Field(default_factory=list)

    @model_validator(mode="after")
    def closing_not_before_opening(self) -> "PolicyExtraction":
        if self.opening_date and self.closing_date and self.closing_date < self.opening_date:
            raise ValueError("closing_date cannot be before opening_date")
        return self
