"""Readings of a question that need more than matching column names: an outcome named by one word of its column, a
number used as a grouping, a count of records, a share past a threshold, and a subject the dataset does not record.

Each function reads only the question and the catalogue. `match(word, token)` is the planner's word comparison.
"""
from __future__ import annotations

import re
from typing import Callable

from app import column_scale
from app.analyst import semantics
from app.inquiry import catalog as cat
from app.inquiry.catalog import Catalog, label

Match = Callable[[str, str], bool]
MAX_GROUPING_LEVELS = 20

# People and things a dataset's records are about. "how many patients" counts them; "which airline" asks for a column.
RECORD_NOUNS = {"record", "row", "case", "entry", "observation", "line", "item"}
ENTITY_NOUNS = {"order", "invoice", "transaction", "customer", "client", "patient", "employee", "student", "pupil",
                "flight", "visit", "encounter", "product", "machine", "user", "member", "borrower", "account", "company",
                "player", "farm", "booking", "ticket", "shipment", "person", "people", "worker", "staff", "buyer"}
_SAME_ENTITY = [{"order", "invoice", "basket"}, {"customer", "client", "buyer"}, {"employee", "staff", "worker", "person", "people"},
                {"student", "pupil"}, {"patient"}, {"product", "item", "sku", "stockcode"}, {"encounter", "visit", "admission"}]
# Words that can follow "which" without naming a column.
_GENERAL_NOUNS = RECORD_NOUNS | ENTITY_NOUNS | {
    "one", "ones", "group", "segment", "factor", "variable", "column", "attribute", "feature", "driver", "kind", "type",
    "category", "level", "value", "time", "day", "week", "month", "year", "quarter", "period", "date", "season", "part",
    "area", "section", "band", "range", "thing", "side", "class", "combination", "figure", "measure", "metric", "outcome",
    "result", "reason", "question", "difference", "data", "dataset", "field", "predictor", "cohort", "stage", "step"}
_FILLER = {"the", "a", "an", "our", "their", "of", "in", "on", "to", "for", "and", "or", "is", "are", "be", "being", "been",
           "having", "have", "has", "more", "less", "higher", "lower", "high", "low", "extra", "past", "previous", "poor",
           "good", "bad", "better", "worse", "very", "much", "many", "some", "any", "other", "new", "old", "increased",
           "reduced", "amount", "level", "number", "rate", "size", "use", "using", "change", "changes", "growing",
           "it", "this", "that", "these", "those", "they", "we", "you", "someone", "people", "taking", "getting", "doing",
           "completing", "completed", "attending", "using", "owning", "living", "spending", "working", "making", "going",
           "with", "without", "from", "at", "by", "not", "no", "yes", "average", "total", "daily", "weekly", "monthly"}


def _rows_match(word: str, catalog: Catalog, match: Match) -> bool:
    """Whether a word reaches any column name or any recorded value."""
    for c in catalog.columns.values():
        if any(match(word, t) for t in c.tokens):
            return True
        joined = re.sub(r"[^a-z0-9]", "", c.name.lower())
        if len(word) >= 4 and word in joined:
            return True
        if any(word in cat.tokens(v) for v in c.values):
            return True
    return False


def unrecorded(question: str, catalog: Catalog, match: Match) -> tuple[str, str] | None:
    """(what the question asks about, how it asks: "which" | "effect") when no column or value carries it."""
    words = lambda text: cat.tokens(text)
    effect = re.search(r"\bhow\s+(?:is|are|does|do|did|would|might)\s+(.+?)\s+(?:affect\w*|impact\w*|influenc\w*)\b",
                       question, re.IGNORECASE) or \
        re.search(r"^\s*(?:does|do|did|can|will|would)\s+(.+?)\s+(?:affect\w*|impact\w*|influenc\w*|improve\w*|reduce\w*|"
                  r"increase\w*|decrease\w*|raise\w*|boost\w*|hurt\w*)\b", question, re.IGNORECASE)
    if effect:
        said = effect.group(1)
        found = [w for w in words(said) if w not in _FILLER and len(w) > 1]
        joined = "".join(words(said))
        named = any(re.sub(r"[^a-z0-9]", "", c.lower()) in joined for c in catalog.columns if len(str(c)) >= 2)
        if found and not named and not any(_rows_match(w, catalog, match) for w in found) \
                and not any(_rows_match(a + b, catalog, match) for a, b in zip(found, found[1:])):
            return said.strip(), "effect"
    which = re.search(r"\bwhich\s+([a-z]{4,})\s+(?:has|have|had|gets?|got|is|are|was|were|shows?|generates?|performs?|"
                      r"contributes?|records?|sees?)\b", question, re.IGNORECASE)
    if which:
        noun = (words(which.group(1)) or [""])[0]
        if noun and noun not in _GENERAL_NOUNS and noun not in _FILLER and not _rows_match(noun, catalog, match):
            return which.group(1), "which"
    return None


def outcome_words(question: str, catalog: Catalog, taken: set[int], match: Match) -> list[tuple[str, list[int], str]]:
    """[(column, word positions, the word)]: an outcome named by one word of its column ("default" for "default
    payment next month"), when it is the only column carrying that word."""
    q = cat.tokens(question)
    owners: dict[str, list[str]] = {}
    for c in catalog.columns.values():
        if c.kind not in ("boolean", "category"):
            continue
        for t in set(c.tokens) & semantics._OUTCOME_WORDS:
            if len(t) >= 4:
                owners.setdefault(t, []).append(c.name)
    out = []
    for i, w in enumerate(q):
        if i in taken:
            continue
        for token, columns in owners.items():
            if len(columns) == 1 and match(w, token) and columns[0] not in [o[0] for o in out]:
                out.append((columns[0], [i], w))
    return out


def numbers_as_groups(question: str, catalog: Catalog, hits: list) -> list[str]:
    """Numeric columns of a few steps that the question groups by: "by Education", "which age level"."""
    q = cat.tokens(question)
    out = []
    for h in hits:
        col = catalog.columns.get(h.column)
        if col is None or h.column not in catalog.measures or col.kind not in ("numeric", "boolean") \
                or not 2 <= col.unique <= MAX_GROUPING_LEVELS or col.scale == column_scale.CONTINUOUS:
            continue
        before = q[h.first - 1] if h.first else ""
        after = q[max(h.at) + 1] if max(h.at) + 1 < len(q) else ""
        # "between absences and G3" relates two numbers; "between education levels" is caught by the word that follows
        grouped = before in ("by", "across", "per", "each") or after in ("group", "level", "band", "category", "class") \
            or before == "which"
        others = [x for x in hits if x.column != h.column]
        if grouped and (others or after in ("group", "level", "band", "category", "class")):
            out.append(h.column)
    return out


def _identifier_for(noun: str, catalog: Catalog) -> str | None:
    """The one identifying column a noun names: "customers" -> CustomerID, "orders" -> InvoiceNo."""
    group = next((g for g in _SAME_ENTITY if noun in g), {noun})
    names = [n for n, c in catalog.columns.items() if c.kind in ("identifier", "text")]
    direct = [n for n in names if noun in catalog.col(n).tokens or noun in re.sub(r"[^a-z]", "", n.lower())]
    if len(direct) == 1:
        return direct[0]
    related = [n for n in names if any(g in re.sub(r"[^a-z]", "", n.lower()) for g in group)]
    if len(related) == 1:
        return related[0]
    numbered = [n for n in related if set(catalog.col(n).tokens) & {"id", "no", "number", "nbr"}]
    return numbered[0] if len(numbered) == 1 else None


def entity_group(question: str, catalog: Catalog) -> tuple[str, str] | None:
    """(identifier column, noun) for "which employees ...": the things ranked are named by one repeating identifier."""
    found = re.search(r"\b(?:which|top(?:\s+\d+)?|per|by|each)\s+([a-z]+?)s?\b", question, re.IGNORECASE)
    if not found:
        return None
    noun = (cat.tokens(found.group(1)) or [""])[0]
    if noun not in ("employee", "worker", "person", "patient", "student", "customer"):
        return None
    if any(noun in c.tokens and c.kind not in ("identifier", "text") for c in catalog.columns.values()):
        return None
    column = _identifier_for(noun, catalog)
    if column is None and noun in ("employee", "worker", "person"):
        plain = [n for n in catalog.identifiers if catalog.col(n).tokens == ["id"]]
        column = plain[0] if len(plain) == 1 else None
    if column is None or column not in catalog.repeating():
        return None
    return column, noun


_DISTINCT_ASK = re.compile(
    r"\b(?:how many|what(?:'s| is) the (?:number|count) of|(?:the )?(?:number|count) of|count(?: the)?)\s+"
    r"(?P<how>(?:different|unique|distinct|individual)\s+)?(?P<said>[a-z0-9_]+(?:\s+[a-z0-9_]+){0,3}?)"
    r"(?=\s+(?:are|is|exist|exists|do|does|did|in|there|have|has|appear|appears|were|was|occur|occurs|values?)\b|\s*[?.!,]|\s*$)",
    re.IGNORECASE)
_FILLER_TOKENS = {"the", "a", "an", "of", "per", "in", "for"}
_UNIT_WORDS = {"id", "code", "number", "no", "nbr", "key", "name", "type", "category", "kind", "label", "class", "group"}


def distinct_of(question: str, catalog: Catalog) -> dict | None:
    """"How many unique customer_id are there?", "Count unique region codes": the different values of a column the
    question names (by its name, or by its words: "product categories" -> product_category).

    Only when the wording asks for different values, or for how many of something that is a label or identifier column.
    A measure is never counted this way unless the question says unique/distinct/different."""
    found = _DISTINCT_ASK.search(question)
    if not found:
        return None
    explicit = bool(found.group("how"))
    said = [t for t in cat.tokens(found.group("said")) if t not in _FILLER_TOKENS | {"are", "there", "different", "unique", "distinct"}]
    if not said:
        return None
    scored = []
    for name, col in catalog.columns.items():
        toks = set(col.tokens) - _FILLER_TOKENS
        if not toks or not set(said) <= toks:
            continue
        extra = toks - set(said)
        if extra and not extra <= _UNIT_WORDS:
            continue
        if not explicit and col.kind not in ("identifier", "category", "text", "boolean") and \
                getattr(col, "scale", None) != column_scale.CODE:
            continue
        scored.append((len(extra), 0 if col.kind == "identifier" else 1, name))
    if not scored:
        return None
    scored.sort()
    best = [s for s in scored if s[:2] == scored[0][:2]]
    if len(best) != 1:
        return None                                  # two columns fit equally well: leave it to the usual reading
    name = best[0][2]
    return {"column": name, "noun": f"distinct {label(name)} values", "span": found.span(), "distinct": True}


def counted(question: str, catalog: Catalog, measure_tokens: set[str], match: Match) -> dict | None:
    """What a question counts, when it asks how many: {"column": identifier or None, "noun", "span": (start, end)}."""
    named = distinct_of(question, catalog)
    if named is not None:
        return named
    found = re.search(r"\bhow many\s+(?:different\s+|unique\s+|distinct\s+|individual\s+)?([a-z]+)\b", question, re.IGNORECASE) or \
        re.search(r"\b(?:number|count) of\s+(?:different\s+|unique\s+|distinct\s+)?([a-z]+)\b", question, re.IGNORECASE) or \
        re.search(r"\b(?:most|fewest)\s+(?:different\s+|unique\s+|distinct\s+)?([a-z]+s|people|staff)\b", question, re.IGNORECASE)
    if not found:
        return None
    said = found.group(1).lower()
    noun = (cat.tokens(said) or [""])[0]
    if noun not in ENTITY_NOUNS | RECORD_NOUNS or any(match(noun, t) for t in measure_tokens):
        return None
    if noun in RECORD_NOUNS:
        return {"column": None, "noun": "records", "span": found.span()}
    column = _identifier_for(noun, catalog)
    if column is None and (catalog.identifiers or any(noun in c.tokens for c in catalog.columns.values())):
        # an identifier exists but none is clearly this noun's, or the noun is a column of another kind
        named = [n for n, c in catalog.columns.items() if noun in c.tokens]
        labelled = [n for n in named if catalog.col(n).kind in ("category", "text", "boolean")
                    or getattr(catalog.col(n), "scale", None) == column_scale.CODE]
        if len(labelled) == 1 and len(named) == 1:
            column = labelled[0]                     # "most employees": the different values of the employee column
        elif named:
            return None
    plural = said if said.endswith("s") or said in ("people", "staff") else f"{said}s"
    return {"column": column, "noun": plural, "span": found.span()}


_COMPARE_WORDS = {"below": "<", "under": "<", "less than": "<", "fewer than": "<", "lower than": "<", "above": ">",
                  "over": ">", "more than": ">", "greater than": ">", "higher than": ">", "at least": ">=",
                  "of at least": ">=", "no less than": ">=", "at most": "<=", "no more than": "<=", "up to": "<="}
_SAID = {"<": "below", ">": "above", ">=": "of at least", "<=": "of at most"}
_ASKS_SHARE = re.compile(r"\b(?:share|percentage|percent|proportion|fraction|how many|pass(?:ing)? rate|fail(?:ure|ing)? rate)\b|%",
                         re.IGNORECASE)
_THRESHOLD = re.compile(r"\b(" + "|".join(sorted(_COMPARE_WORDS, key=len, reverse=True)) + r")\s+(-?\d+(?:\.\d+)?)(?![\d.]*\s*"
                        r"(?:days?|weeks?|months?|quarters?|years?)\b)", re.IGNORECASE)


def threshold(question: str, catalog: Catalog, hits: list) -> dict | None:
    """A rate target for "what share ... G3 below 10": the one numeric column named, compared with the number given."""
    if not _ASKS_SHARE.search(question):
        return None
    found = _THRESHOLD.search(question)
    if not found:
        return None
    numeric = [h for h in hits if h.column in catalog.measures and catalog.col(h.column).kind == "numeric"
               and catalog.col(h.column).scale != column_scale.CODE]
    if not numeric:
        return None
    position = len(cat.tokens(question[:found.start()]))
    column = min(numeric, key=lambda h: abs(max(h.at) - position)).column
    op, limit = _COMPARE_WORDS[found.group(1).lower()], float(found.group(2))
    shown = f"{limit:g}"
    return {"kind": "rate", "columns": [column], "op": op, "threshold": limit, "level": None, "agg": "rate",
            "label": f"share of records with {label(column)} {_SAID[op]} {shown}"}


def pass_choices(question: str, catalog: Catalog, series: list[str]) -> dict | None:
    """The question to ask when "pass rate" or "fail rate" is wanted and nothing says what passing is."""
    found = re.search(r"\b(pass|fail)(?:ing|ure)?\s+rates?\b", question, re.IGNORECASE)
    if not found or _THRESHOLD.search(question) or \
            any({"pass", "passed", "fail", "result"} & set(c.tokens) and c.kind in ("boolean", "category")
                for c in catalog.columns.values()):
        return None
    scored = series[:1] or [m for m in catalog.measures if set(catalog.col(m).tokens) & {"score", "mark", "grade"}][:3]
    if not scored:
        return None
    word = found.group(1).lower()
    options = []
    for column in scored:
        col = catalog.col(column)
        if col.maximum is None:
            continue
        top = 100 if 20 < col.maximum <= 100 else col.maximum
        for mark in (round(top * 0.5), round(top * 0.4)):
            op = "of at least" if word == "pass" else "below"
            options.append({"label": f"{label(column)}: {word} is {op} {mark:g}",
                            "question": f"What share of records have {column} {op} {mark:g}?"})
    if not options:
        return None
    return {"reason": f"No column records who passed, and the {word} mark is not written in the data. Which result counts, "
                      f"and what is the mark? Choose one, or ask for “the share with {scored[0]} below” your own mark.",
            "options": options[:6]}
