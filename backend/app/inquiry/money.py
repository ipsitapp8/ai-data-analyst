"""Revenue in questions about one point in time: which groups bring in the most, and what goes with a larger line.

When no column records revenue it is worked out record by record (app.revenue) and carried as a column of the frame
for the length of the investigation. The plan keeps the formula, so a retried or followed-up investigation, and the
independent recomputation of the headline figures, calculate it the same way from the file."""
from __future__ import annotations

import re

import pandas as pd

from app import metric_engine as me
from app import revenue
from app.inquiry import measures

COLUMN = "calculated revenue"
# Asking for amounts added up by group, as opposed to the size of a typical record.
_TOTALS = re.compile(r"\btotal(?:s|led)?\b|\bsum\b|\bmost\b|\bleast\b|\btop\b|\bbottom\b|\brank\w*\b|\bhighest\b|\blowest\b|"
                     r"\bbiggest\b|\blargest\b|\bsmallest\b|\bbest\b|\bworst\b|\bgenerat\w+|\bbr(?:ing|ought|ings)\w* in\b|\bleading\b|"
                     r"^\s*(?:show (?:me )?|what is )?(?:the )?(?:\w+ )?(?:revenue|sales|turnover)\s+(?:by|per|for each|in each|across)\b",
                     re.IGNORECASE)
_PER_RECORD = re.compile(r"\b(?:average|mean|median|typical\w*)\b|\bdriv\w+|\bfactor\w*|\baffect\w*|\bimpact\w*|\binfluenc\w*|"
                         r"\bexplain\w*|^\s*why\b|\bgrow\w*|\bchang\w+|\bdistribut\w+|\boutliers?\b|\bunusual\b|"
                         r"\bper\s+(?:order|record|line|transaction|row|sale|unit|item|"
                         r"invoice|visit|customer|basket)\b|\bsignificant\w*|\bdiffer\w*|\bassociat\w+|\brelationship\b", re.IGNORECASE)
# Words for the things revenue is listed by, and the column names that identify each.
ENTITIES = {"product": ("product", "item", "sku", "stockcode", "description"), "item": ("item", "product", "sku", "stockcode", "description"),
            "customer": ("customer", "client", "buyer"), "client": ("client", "customer"), "country": ("country",),
            "region": ("region", "territory", "zone"), "store": ("store", "shop", "outlet", "branch"),
            "category": ("category",), "channel": ("channel",), "invoice": ("invoice",), "order": ("order", "invoice")}


def wants_totals(question: str) -> bool:
    return bool(_TOTALS.search(question)) and not _PER_RECORD.search(question)


_ORDER_VALUE = re.compile(r"\b(?:order|basket|invoice|transaction)\s+(?:value|size)s?\b|\baov\b", re.IGNORECASE)
_PER_ROW_FILTERS = {"==", "!=", "in", "not_in"}


def asks_order_value(question: str) -> bool:
    return bool(_ORDER_VALUE.search(question or ""))


def row_tree(formula: str):
    """The per-record arithmetic of a formula that is one sum over records; None for any other formula (a ratio, an
    average, a count), which has no value for a single record."""
    parsed = me.parse_formula(formula)
    if parsed.tree[0] != "agg" or len(parsed.aggregations) != 1:
        return None
    function, over = parsed.aggregations[0]
    if function != "sum" or over is None:
        return None
    return over.tree if isinstance(over, me.RowExpr) else ("col", over)


def calculation(df: pd.DataFrame, metrics: list[dict] | None = None) -> tuple[dict | None, str]:
    """(how revenue is worked out record by record for this file, a note to give with the answer).

    A team's approved definition comes first, when it is a total of one value per record and no column already records
    revenue. Otherwise app.revenue derives it from quantity, price and discount. (None, "") when a column records
    revenue or it cannot be decided."""
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    found = revenue.derive(df, numeric)
    if COLUMN in df.columns:
        return None, ""
    approved = [m for m in metrics or [] if revenue.asks_revenue(f"{m.get('matched_term', '')} {m.get('name', '')}")]
    if len(approved) == 1:
        metric = approved[0]
        said = f"The team's approved metric '{metric['name']}' ({metric['formula']})"
        try:
            tree = row_tree(metric["formula"])
        except me.FormulaError:
            tree = None
        filters = [dict(f) for f in metric.get("filters") or []]
        if found is not None and found.ok and found.recorded:
            if metric["formula"].strip() != found.formula:
                return None, (f"{said} is not applied here: the recorded column '{found.recorded}' is analysed. Comparisons "
                              "between two periods use the approved definition.")
        elif tree is None or any(f.get("op") not in _PER_ROW_FILTERS for f in filters):
            note = (f"{said} is not a plain total of one value per record, or has a filter that cannot be applied record by "
                    "record, so this analysis does not use it.")
            made, _ = calculation(df)
            return made, note
        else:
            inputs = [c for c in me.parse_formula(metric["formula"]).columns if c in df.columns]
            return {"column": COLUMN, "formula": metric["formula"], "label": metric["name"], "inputs": inputs,
                    "filters": filters, "approved": metric["name"],
                    "notes": [f"{said} is applied to each record, then added up."]}, ""
    if found is None or not found.ok or found.recorded:
        return None, ""
    return {"column": COLUMN, "formula": found.formula, "label": found.label, "inputs": found.columns,
            "notes": found.notes}, ""


def with_calculated(df: pd.DataFrame, calculated: dict) -> pd.DataFrame:
    """The frame with the calculated column added. Blank where a record lacks what the calculation needs."""
    if calculated["column"] in df.columns:
        return df
    if calculated.get("derive"):            # worked out from the record before it (returns, drawdowns)
        return df.assign(**{calculated["column"]: measures.derive(df, calculated)})
    return df.assign(**{calculated["column"]: me.row_values(df, row_tree(calculated["formula"]))})


def over_orders(catalog, calculated: dict) -> None:
    """Ratios built on the calculated column are written with its formula, so they can be recomputed from the file."""
    for ratio in catalog.ratios:
        if calculated["column"] in ratio["columns"] and ratio["numerator"] == f'sum("{calculated["column"]}")':
            ratio["numerator"] = calculated["formula"]
            ratio["columns"] = [*calculated["inputs"], *[c for c in ratio["columns"] if c != calculated["column"]]]


def for_other_engines(parent: dict, calculated: dict) -> dict:
    """An earlier plan about calculated revenue, as a follow-up that does not analyse record by record inherits it: a
    change between periods gets the formula itself; any other subject starts without the calculated column."""
    column, out = calculated["column"], {**parent, "calculated": None}
    for key in ("target", "other"):
        if column in ((out.get(key) or {}).get("columns") or []):
            out[key] = None
    if column in ((parent.get("target") or {}).get("columns") or []):
        out["target"] = {"kind": "derived", "columns": calculated["inputs"], "agg": "formula", "additive": True,
                         "label": "revenue", "formula": calculated["formula"], "metric_label": calculated["label"]}
    return out


def is_entity(column: str) -> bool:
    """Whether a column's name says it identifies the things a total is listed by, so each value is its own group."""
    plain = re.sub(r"[^a-z]", "", str(column).lower())
    return any(re.fullmatch(rf"(?:{'|'.join(names)})s?(?:id|no|num|number|code|name|key)?", plain) for names in ENTITIES.values())


def names_a_grouping(question: str) -> bool:
    """Whether the question lists by something ("by region", "per store"), whether or not a column records it."""
    return bool(re.search(rf"\b(?:by|per|for each|in each|across)\s+(?:{'|'.join(ENTITIES)}|categorie)s?\b", question, re.IGNORECASE))


def grouping_candidates(question: str, columns: list[str], taken: set[str]) -> tuple[list[str], str]:
    """(columns that could be what the question lists by, the word that says so): "top products" -> the product columns."""
    for word in re.findall(r"[a-z]+", question.lower()):
        noun = word[:-3] + "y" if word.endswith("ies") else word[:-1] if word.endswith("s") else word
        if noun not in ENTITIES:
            continue
        pattern = re.compile(rf"(?:{'|'.join(ENTITIES[noun])})s?(?:id|no|num|number|code|name|key)?")
        found = [c for c in columns if c not in taken and pattern.fullmatch(re.sub(r"[^a-z]", "", str(c).lower()))]
        if found:
            named = [c for c in found if re.sub(r"[^a-z]", "", c.lower()) in (noun, f"{noun}name")]
            return named or found, noun
    return [], ""


def amount_series(df, metrics=None):
    """The revenue of each record, the same one used everywhere: a recorded amount, or quantity x price less discount.
    Returns (series, plain-words description), or None when the data has neither."""
    from app import revenue  # noqa: PLC0415
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    found = revenue.derive(df, numeric)
    if found is not None and found.ok and found.recorded:
        return pd.to_numeric(df[found.recorded], errors="coerce"), f"the total of '{found.recorded}'"
    made, _ = calculation(df, metrics)
    if not made:
        return None
    return with_calculated(df, made)[made["column"]], "revenue calculated record by record: " + (found.label if found else made["formula"])
