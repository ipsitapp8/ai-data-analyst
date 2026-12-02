"""How people's words reach a dataset's column names.

Nothing here knows a particular dataset: a reading needs a column whose own name carries the words, and exactly one
column to fit. Every reading that is not the column's name as written is reported to the user as an assumption.
"""
from __future__ import annotations

import re

from app.inquiry import catalog as cat
from app.inquiry.catalog import Catalog

# Different words for one thing. Used only when no column matches the question's word itself.
MORE_SYNONYMS = [
    {"cancel", "cancelled", "canceled", "cancellation"},
    {"passenger", "pax", "traveller", "traveler"},
    {"delay", "delayed", "late", "lateness"},
    {"default", "defaulter", "defaulted"},
    {"readmit", "readmitted", "readmission"},
    {"close", "closing", "closed"},
    {"open", "opening"},
    {"fail", "failed", "failure", "breakdown"},
    {"fertiliser", "fertilizer"},
    {"absence", "absent", "absenteeism"},
    {"enrol", "enroll", "enrolment", "enrollment", "enrolled"},
    {"medication", "medicine", "drug"},
    {"rain", "rainfall"},
]

# Units written into a name say how the number is measured, not what it is: "ADR (EUR)", "Tool wear [min]", "yield_t_ha".
_UNIT_WORDS = {"eur", "usd", "gbp", "inr", "jpy", "aud", "cad", "k", "kg", "g", "t", "ha", "m", "km", "cm", "mm", "l",
               "ml", "s", "sec", "secs", "min", "mins", "hr", "hrs", "ms", "rpm", "nm", "pct", "percent", "kwh", "mw"}


def unit_tokens(name: str) -> set[str]:
    """The words of a column name that only give its unit; empty when nothing else would be left."""
    words = cat.tokens(name)
    units: set[str] = set()
    for inside in re.findall(r"[(\[]([^)\]]*)[)\]]", str(name)):
        units |= set(cat.tokens(inside))
    i = len(words) - 1
    while i > 0 and words[i] in _UNIT_WORDS:
        units.add(words[i])
        i -= 1
    return units if set(words) - units else set()


# (what a person says, the words a column's name must carry: the first set that names exactly one column wins, domains
# it applies to or None for every dataset)
_PHRASES: list[tuple[str, list[set[str]], set[str] | None]] = [
    (r"length[- ]of[- ]stay|\blos\b", [{"time", "hospital"}, {"length", "stay"}, {"los"}, {"stay"}], None),
    (r"\bstay(?:s|ed)?(?= (?:longer|shorter)\b)|(?<=\blonger )stays?\b|(?<=\bshorter )stays?\b", [{"time", "hospital"}, {"length", "stay"}, {"los"}, {"stay"}], None),
    (r"\bclosing prices?\b", [{"close"}], None),
    (r"\bopening prices?\b", [{"open"}], None),
    (r"\btrading volumes?\b", [{"volume"}], None),
    (r"\bpassenger (?:demand|numbers?|traffic|volumes?|counts?)\b|\bpassengers\b", [{"pax"}, {"passenger"}], None),
    (r"\bwork ?loads?\b", [{"workload"}, {"work", "load"}], None),
    (r"\b(?:crop )?productivity\b", [{"yield"}], {"agriculture"}),
    (r"\bcredit limits?\b", [{"limit", "bal"}, {"credit", "limit"}], None),
]


def phrases(question: str, catalog: Catalog, domain: str | None = None) -> tuple[str, list[str]]:
    """(the question with a recognised phrase replaced by the one column it names, what was read how)."""
    notes: list[str] = []
    for pattern, wanted, domains in _PHRASES:
        if domains and domain not in domains:
            continue
        found = re.search(pattern, question, re.IGNORECASE)
        if not found:
            continue
        said = found.group(0)
        plain = " ".join(cat.tokens(said))
        if any(" ".join(c.tokens) == plain for c in catalog.columns.values()):
            continue                                     # a column is written that way already
        for words in wanted:
            fits = [c.name for c in catalog.columns.values() if words <= set(c.tokens)]
            if len(fits) == 1:
                question = question[:found.start()] + fits[0] + question[found.end():]
                notes.append(f"“{said}” is read as the column '{fits[0]}'.")
                break
    return question, notes
