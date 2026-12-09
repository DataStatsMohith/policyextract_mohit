# Labelling guide

How to label one document by hand. The system prompt in `app/extractor.py` states the same
rules, so a change here must be made there too.

## The one rule behind all the others

Label **only what the document's text says**. Do not use the dates in `data/manifest.csv`,
the GOV.UK web page, or what you already know. If the text does not say it, the answer is
`null` (for dates) or an empty list.

## Process

- Label each document in one pass.
- Label blind: do not look at any model output for the document, before or while labelling.
- Write doubtful cases in a `notes` field, with what you chose and why.
- This guide is **frozen once labelling starts**. Do not change a rule part way through; record
  the problem in `notes` instead.

## Evidence quotes

Every deadline and key proposal needs a quote:

- copied exactly from the text, not reworded
- one continuous passage, with no "..." and no joining of separate sentences
- long enough to show the point, usually one sentence

Differences in spacing and in the style of quote marks do not matter.

## title

The title of the document, as on the first line of the text.

## document_type

| Value | Use it when the text |
|---|---|
| `consultation_outcome` | contains the outcome of a consultation or the government's response |
| `consultation` | contains only the consultation itself |
| `guidance` | explains rules or what to do |

A document that holds both the original consultation and the response is a
`consultation_outcome`.

## departments

Every organisation on the "Published by" line, written as it appears there. Do not add
organisations that are only mentioned elsewhere.

## opening_date and closing_date

`opening_date` is the date the consultation opens. `closing_date` is the **final date for
responses** to the consultation. Other dates, such as a date to register interest, are not the
closing date: put them in `deadlines` if they are exact.

- Fill a date only if the text states it. Otherwise it is `null`.
- Do not calculate a date. "Open for nine weeks" with no start date gives no opening date.
  "Runs for 8 weeks from 1 May 2025" gives an opening date, but no closing date.
- A date without a year counts only if the same passage makes the year clear, as in
  "from 15 February to 10 May 2022". Otherwise it is `null`.
- If the text says the closing date was moved, use the new one.
- Guidance normally has neither.

## deadlines

Dates **other than** the opening and closing dates when something **this document** proposes,
requires or announces is due or takes effect, in the past or the future. For example: when the
government will respond, or when new rules apply.

- Dates of earlier laws or events that are only background do not count. "Came into force on
  22 July 2013" is background unless the document is about that very change.
- Never repeat the opening or closing date here.
- Leave out publication and update dates, and privacy notice dates.
- Include only exact dates (day, month and year). "Spring 2026" is not one.
- Each needs a short description, the date and an exact quote.

## key_proposals

Up to 7, each with a one-sentence summary and an exact quote.

1. First take **firm** proposals: "we propose", "the government will".
2. Only if places are left, add items the text says are being **considered**.

If there are more than 7 firm proposals, take the 7 the document treats as most important.

- In a `consultation_outcome`, these are what the government says it will do.
- In `guidance`, leave the list empty unless the text announces proposed changes.

## who_is_affected

Groups the change or the guidance **applies to**, named as the text names them, for example
"managers of Alternative Investment Funds".

- Not people who are only invited to respond, or who "may be interested".
- List each group once.
- Empty if the text names none.

## geographic_scope

Where the change or guidance applies, only if the text says so.

| The text says | Label |
|---|---|
| UK, United Kingdom | England, Scotland, Wales, Northern Ireland |
| Great Britain | England, Scotland, Wales |
| named nations, such as "England and Wales" | those nations |
| nothing about where it applies | empty |

A place name that does not describe where it applies does not count: "UK government",
"UK GDPR" or a postal address.
