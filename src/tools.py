"""Custom tools the agent can call (R8).

`search_calendar` is exposed to the LLM with `bind_tools`, so the model decides the
arguments; the Python code does the exact date arithmetic (LLMs are bad at dates).
"""
import os
import unicodedata
from datetime import date

import pandas as pd
from langchain_core.tools import tool

from src.config import CALENDAR_CSV

_CAL = pd.read_csv(CALENDAR_CSV, parse_dates=["start", "end"])

# Words that carry no meaning for matching
_STOP = {"de", "del", "la", "las", "el", "los", "y", "en", "por", "the", "of", "a", "an",
         "and", "for", "to", "is", "when", "cuando", "que", "what", "date", "fecha", "2026"}


def today() -> date:
    """Today's date. Set UNIDESK_TODAY=YYYY-MM-DD to make evaluations reproducible."""
    fixed = os.getenv("UNIDESK_TODAY")
    return date.fromisoformat(fixed) if fixed else date.today()


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text).lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def _tokens(text: str) -> set[str]:
    words = _norm(text).replace(",", " ").replace(":", " ").replace("/", " ").split()
    # crude stemming so 'matricula' matches 'matriculas', 'exam' matches 'exams'
    return {w.rstrip("s") for w in words if w not in _STOP and len(w) > 2}


def days_until(target: date, ref: date | None = None) -> int:
    return (target - (ref or today())).days


def _status(start: date, end: date, ref: date) -> str:
    if ref < start:
        return f"in {days_until(start, ref)} days"
    if ref <= end:
        return "ongoing now"
    return f"finished {-days_until(end, ref)} days ago"


@tool
def search_calendar(keywords: str, period: str = "any") -> str:
    """Search the official Yachay Tech 2026 undergraduate academic calendar.

    Args:
        keywords: a few keywords describing the event, in Spanish or English,
            e.g. "matrículas extraordinarias", "final exams", "feriado", "último día de clases".
        period: "2026SEM01", "2026SEM02", "INTERSEMESTRAL" or "any".
    Returns matching events with start/end dates and how many days are left.
    """
    query = _tokens(keywords)
    ref = today()
    df = _CAL if period not in {"2026SEM01", "2026SEM02", "INTERSEMESTRAL"} else _CAL[_CAL.period == period]

    scored = []
    for row in df.itertuples():
        event_tokens = _tokens(f"{row.event_es} {row.event_en}")
        score = len(query & event_tokens)
        if score:
            scored.append((score, row))
    if not scored:
        return "NO_RESULTS"

    best = max(s for s, _ in scored)
    lines = [f"Today is {ref.isoformat()}."]
    matches = [row for s, row in scored if s == best]
    # upcoming/ongoing events first (chronological), then past events (most recent first)
    upcoming = sorted([r for r in matches if r.end.date() >= ref], key=lambda r: r.start)
    past = sorted([r for r in matches if r.end.date() < ref], key=lambda r: r.start, reverse=True)
    for row in upcoming + past:
        s, e = row.start.date(), row.end.date()
        when = s.isoformat() if s == e else f"{s.isoformat()} to {e.isoformat()}"
        lines.append(f"- [{row.period}] {row.event_es} ({row.event_en}): {when} -> {_status(s, e, ref)}")
    return "\n".join(lines[:9])


TOOLS = [search_calendar]
