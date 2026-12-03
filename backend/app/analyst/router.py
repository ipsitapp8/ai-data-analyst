"""Requests the fine-tuned planner has no tool for, routed to deterministic
tools before the model is asked.

The model was trained and evaluated on a fixed tool catalogue (tools.TOOLS);
adding tools to its prompt would change what it was evaluated on. So dataset
understanding, data quality, outliers, trends, unusual patterns and general
what-if scenarios are recognised here by their wording and answered by the
tools below. Every such answer is labelled "Silt tool router" with the reason;
it is never presented as the model's plan. Anything not clearly one of these
goes to the model as before.

Also here: the train/test split and seed a user asks for in words
("use a 70/30 split, seed 7"), applied to Random Forest training.
"""
from __future__ import annotations

import re

import pandas as pd

from app.analyst import overview, scenario
from app.analyst.business import Insufficient
from app.analyst.data import business_roles, find_column, kind_of

_PCT = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:%|percent\b|per cent\b|percentage points?\b|pp\b|points?\b)")
_SPLIT = re.compile(r"\b(80|75|70)\s*/\s*(20|25|30)\b")


def ml_options(message: str) -> dict:
    low = message.lower()
    out = {}
    m = _SPLIT.search(low)
    if m and int(m.group(1)) + int(m.group(2)) == 100:
        out["test_size"] = int(m.group(2)) / 100
    else:
        t = re.search(r"(20|25|30)\s*%?\s*(?:test|for testing|held[- ]out)", low) or \
            re.search(r"test(?:ing)?\s*(?:set|share|size|split)?\s*(?:of|=|:)?\s*(20|25|30)\s*%", low)
        if t:
            out["test_size"] = int(t.group(1)) / 100
    s = re.search(r"\b(?:seed|random state|random_state)\s*(?:=|:|of)?\s*(\d{1,9})\b", low)
    if s:
        out["seed"] = int(s.group(1))
    return out


def _numeric_named(df: pd.DataFrame, low: str) -> list[str]:
    cols = [c for c in find_column(df, low) if kind_of(df[c]) == "numeric"]
    if not cols and re.search(r"\b(salar(y|ies)|pay|wages?|earnings)\b", low):
        cols = [c for c in df.columns if kind_of(df[c]) == "numeric" and re.search(r"salar|income|pay|wage|earning", c.lower())]
        if not cols:      # no salary column: pay in an hourly dataset is its rate
            cols = [c for c in df.columns if kind_of(df[c]) == "numeric" and re.search(r"(hourly|pay|wage)_?rate|^rate$",
                                                                                      c.lower())]
    if not cols:
        # "salaries", "sales", "revenue": find_column handles plurals; try word stems as a fallback
        for c in df.columns:
            stem = re.sub(r"[^a-z]", "", c.lower())[:5]
            if kind_of(df[c]) == "numeric" and len(stem) >= 4 and re.search(rf"\b{stem}", low):
                cols.append(c)
    if not cols:
        # "the rate" when exactly one numeric column has the word rate in its name (hourly_rate): that column.
        # Two or more (hourly_rate, overtime_rate) stay unresolved, so the caller asks which.
        words = set(re.findall(r"[a-z]+", low)) - {"total", "value", "number", "amount", "count", "the", "per", "of"}
        for w in words:
            hits = [c for c in df.columns if kind_of(df[c]) == "numeric" and len(w) >= 4
                    and w in re.split(r"[^a-z0-9]+", str(c).lower())]
            if len(hits) == 1 and hits[0] not in cols:
                cols.append(hits[0])
        if len(cols) > 1:
            cols = []
    return cols


def direction_of(low: str) -> int:
    return -1 if re.search(r"decreas|reduc|cut|drop|fall|lower|declin|shrink", low) else 1


def _clarify(question: str, options: list[str], why: str) -> dict:
    return {"type": "clarify", "question": question, "options": options[:8], "router": why}


# What a question is ABOUT (the data itself) and what it ASKS (explain / find patterns / suggest), recognised from
# its parts rather than from a list of whole sentences: "Give me an overview of this file", "What is this data
# about?", "Describe the columns", "What does each row represent?" are one intent with many wordings.
_DATA_REF = (r"\b(?:data|dataset|data ?set|datasets|file|files|table|spreadsheet|sheet|csv|excel|columns?|fields?|"
             r"variables?|features?|attributes?|rows?|records?|entries|schema|structure|it|this|contents?)\b")
_EXPLAIN_CUE = (r"\b(?:explain\w*|describ\w*|overview|summar\w*|introduc\w*|walk me through|tell me about|what(?:'s| is| are) "
                r"(?:in|inside)|what (?:is|are) (?:this|these|the|it)\b.*\babout|about\?|contain\w*|represent\w*|"
                r"stand for|mean(?:s|ing)?|what kind of|what type of|what sort of|look like|understand|make sense of|"
                r"profile|structure|what (?:is|are) (?:the )?(?:columns|fields|variables))\b")
_PATTERN_CUE = (r"\b(?:patterns?|insights?|findings?|takeaways?|stand(?:s)? out|notable|noteworthy|interesting|"
                r"important (?:things|points|facts|trends|patterns|relationships)|key (?:points|facts|trends|results|"
                r"relationships)|highlights?|what can (?:i|we|you) learn|what do(?:es)? (?:the|this) (?:data|numbers) "
                r"(?:say|tell|show))\b")
_NEXT_CUE = (r"\b(?:look into|look at next|investigate|explore (?:next|further)|what (?:should|could|can) (?:i|we) "
             r"(?:do|ask|analy[sz]e|check|look|focus|explore)|where (?:should|do|can) (?:i|we) start|next steps?|what "
             r"else|what next|what questions)\b")


def general_intent(low: str, df: pd.DataFrame) -> dict | None:
    """Overview / patterns / next-steps requests, whatever their wording. A question that names a column or asks
    for a computation (total, average, by ..., predict) is not one of these."""
    if re.search(r"\b(total|sum|average|mean|median|count|how many|how much|predict|forecast|by \w+|per \w+|top \d|"
                 r"compare|versus|vs\.?|correlat|relationship between|trend|over time|chart|plot|graph)\b", low):
        return None
    names = [c for c in df.columns if len(str(c)) > 2 and re.search(rf"\b{re.escape(str(c).lower())}\b", low)]
    if re.search(_PATTERN_CUE, low) and not names:
        return {"type": "router", "tool": "patterns", "args": {}, "reason": "important patterns"}
    if re.search(_NEXT_CUE, low) and not names:
        return {"type": "router", "tool": "understand", "args": {"focus": "suggestions"}, "reason": "suggested next analyses"}
    if re.search(_EXPLAIN_CUE, low) and re.search(_DATA_REF, low) and not names:
        return {"type": "router", "tool": "understand", "args": {}, "reason": "dataset overview"}
    return None


_PERIODIC = re.compile(r"\btrends?\b|over time|\b(?:daily|weekly|monthly|quarterly|yearly|annual(?:ly)?)\b|"
                       r"\b(?:by|per|each|every|a|month by|week by)\s+(?:day|week|month|quarter|year)\b|time series", re.I)
_RECORD_WORDS = {"record", "records", "row", "rows", "entry", "entries", "visit", "visits", "admission", "admissions",
                 "order", "orders", "transaction", "transactions", "booking", "bookings", "ticket", "tickets",
                 "case", "cases", "appointment", "appointments", "signup", "signups", "registration", "registrations",
                 "enrolment", "enrolments", "enrollment", "enrollments", "application", "applications", "claim",
                 "claims", "trip", "trips", "ride", "rides", "call", "calls", "incident", "incidents", "event", "events"}
_BACKREF = re.compile(r"\b(that|those|it|them|this|these|same|previous|last (?:one|result|answer))\b", re.I)


def record_count_trend(message: str, df: pd.DataFrame) -> dict | None:
    """"Show the monthly patient visit trend", "how many patients visited each month", "orders per week": the number
    of records (or of distinct patients / customers) per calendar period -- a COUNT over a date column, never a
    value-frequency table of an id and never one total for all time. None unless the data has a date column, the
    message asks about time, names no numeric measure, and names what is counted (records, visits, orders, the
    things an id column identifies, or "how many / number of"). A message that refers back ("plot that per month")
    is the follow-up handlers' and is left alone."""
    low = message.lower()
    if not _PERIODIC.search(low) or _BACKREF.search(low):
        return None
    dates = [c for c in df.columns if kind_of(df[c]) == "datetime"]
    if not dates:
        return None
    from app.analyst import intent
    from app.analyst import semantics
    from app.analyst.deliverables import _group_col, _stem, measures_in
    from app.analyst.schema_profile import _tokens as col_tokens
    prof = semantics.profile(df)
    if measures_in(message, df, prof) or _numeric_named(df, low):
        return None                       # a measure is named: the measure's own trend
    if _group_col(message, df, prof):
        return None                       # "visits per month by city": a breakdown, not one series
    words = re.findall(r"[a-z]+", low)
    date_words = {col_tokens(c)[0] for c in dates if col_tokens(c)}
    roles = prof["roles"]
    counted, noun = None, None
    for w in words:
        if w in _RECORD_WORDS or _stem(w) in {_stem(x) for x in date_words}:
            noun = noun or w
            continue
        c = intent.count_target(w, df, roles) if len(w) > 3 else None
        if c is not None and roles.get(c, {}).get("role") == "identifier":
            counted, noun = counted or c, noun or w
        elif intent._is_record_noun(w, df, roles) and len(w) > 3:  # noqa: SLF001 - "patients" with one id per record
            noun = noun or w
    asks_count = bool(re.search(r"\b(how many|number of|count|counts|volume|footfall)\b", low))
    if noun is None and not asks_count:
        return None
    if re.search(r"\b(average|mean|median|total|sum)\b", low) and not asks_count:
        return None                       # "average per month" of something unnamed: the measure is asked about
    from app.analyst.followup import auto_freq
    date = next((c for c in dates if _stem(col_tokens(c)[0]) == _stem(noun or "")), dates[0]) if noun else dates[0]
    freq = ("W" if re.search(r"week", low) else "Q" if re.search(r"quarter", low) else "Y" if re.search(r"year|annual", low)
            else "M" if re.search(r"month", low) else "D" if re.search(r"\b(day|daily)\b", low) else auto_freq(df[date]))
    return {"type": "router", "tool": "trend", "args": {"value": counted, "freq": freq, "agg": "count", "date": date},
            "reason": "records counted per period"}


def route(message: str, df: pd.DataFrame, memory: dict | None = None) -> dict | None:
    """A plan for a request the planner's tools do not cover, or None. `memory` holds the group
    the previous answer ranked first, so "why is that region better?" knows which one."""
    low = message.lower().strip()
    # Wording is matched with column names blanked out, so a column called "monthly_income" is not read as
    # "monthly"; columns are found in the original text.
    bare = low
    for c in sorted(df.columns, key=len, reverse=True):
        for form in {c.lower(), c.lower().replace("_", " ")}:
            bare = re.sub(rf"(?<![a-z0-9_]){re.escape(form)}(?![a-z0-9_])", " ", bare)
    roles = business_roles(df)["roles"]
    numeric = [c for c in df.columns if kind_of(df[c]) == "numeric" and not overview._id_like(c, df[c])]  # noqa: SLF001

    # --- why does a group do better: compare it with the rest --------------------
    if re.search(r"\bwhy\b.*\b(better|higher|best|more|outperform|lead|ahead|top|stronger|worse|lower|weaker)\b", bare) \
            and not re.search(r"recommend|suggest|predict|model", bare):
        last = (memory or {}).get("last_focus")
        named = None
        for c in df.columns:
            if kind_of(df[c]) == "categorical" and df[c].nunique() <= 50:
                hit = [v for v in df[c].dropna().astype(str).unique() if re.search(rf"\b{re.escape(v.lower())}\b", low)]
                if hit:
                    named = {"group_column": c, "group": hit[0], "outcome": (last or {}).get("outcome")}
                    break
        focus = named or last
        if focus:
            return {"type": "router", "tool": "drivers", "args": focus, "reason": "comparing a group with the rest"}
        return _clarify("Which group should I compare with the rest? Ask a ranking question first (for example "
                        "'Which region has the highest sales?') or name the group.", [], "group to explain")

    # --- dataset understanding -------------------------------------------------
    general = general_intent(low, df)
    if general:
        return general
    if re.search(r"\bunderstand (it|this|the (data|dataset|file))|summari[sz]e (it|the|this|my)\b.*\b(data|dataset|file)?|"
                 r"what('s| is) in (this|the|my) (data|dataset|file)|describe (the|this|my) (data|dataset|file)|"
                 r"tell me about (this|the|my) (data|dataset|file)|overview of (the|this|my) (data|dataset)|"
                 r"explore (the|this|my) (data|dataset)|explain (the|this|my) (data|dataset|file)|^(summary|overview)\W*$|what (does|is) (this|the) dataset", low):
        return {"type": "router", "tool": "understand", "args": {}, "reason": "dataset overview"}
    if re.search(r"what should (i|we) (investigate|look at|analy[sz]e|ask)|what (else )?can (i|we) (ask|analy[sz]e|do)|"
                 r"suggest (some )?(analys|questions)|where (should|do) (i|we) start", low):
        return {"type": "router", "tool": "understand", "args": {"focus": "suggestions"}, "reason": "suggested next analyses"}
    if re.search(r"missing (values|data)|null values|\bnulls?\b|data quality|duplicate|how clean|incomplete", bare):
        return {"type": "router", "tool": "missing_values", "args": {}, "reason": "data quality"}
    if re.search(r"outlier|unusual (values?|records?|rows?|entries|observations?)|anomal|extreme values?", bare):
        named = _numeric_named(df, low)
        return {"type": "router", "tool": "outliers", "args": {"column": named[0]} if named else {}, "reason": "outliers"}
    if re.search(r"unusual pattern|interesting pattern|find (any )?patterns|what stands out|anything (unusual|interesting)|"
                 r"conclusions?|insights?|key findings|takeaways?|what does (the|this) data (tell|say|show)", low):
        return {"type": "router", "tool": "patterns", "args": {}, "reason": "unusual patterns"}

    # --- trends over time --------------------------------------------------------
    counted = record_count_trend(message, df)
    if counted is not None:
        return counted
    if re.search(r"\btrends?\b|over time|monthly|by month|per month|each month|month by month|weekly|by week|"
                 r"quarterly|by quarter|time series", bare):
        dates = [c for c in df.columns if kind_of(df[c]) == "datetime"]
        named = _numeric_named(df, low)
        value = named[0] if named else (roles.get("revenue") or (numeric[0] if len(numeric) == 1 else None))
        from app.analyst.scope import year_column
        year = year_column(df) if not dates else None
        if not dates and not year:
            return {"type": "decline", "reason": "This dataset has no date or year column, so a trend over time cannot "
                                                 "be computed.", "router": "trend over time"}
        if value is None or value == year:
            return _clarify("Which value should I show over time?", [c for c in numeric if c != year], "trend")
        from app.analyst.followup import RATE_LIKE, auto_freq
        if dates:
            freq = ("W" if re.search(r"week", low) else "Q" if re.search(r"quarter", low) else
                    "M" if re.search(r"month", low) else "D" if re.search(r"\b(day|daily)\b", low) else auto_freq(df[dates[0]]))
        else:
            freq = "Y"
        # levels, rates and per-unit values are averaged per period; amounts are totalled
        level = re.search(r"per|capita|exp|expectancy|price|rate|ratio|pct|percent|score|index|age|temp|level|avg|"
                          r"average|mean|margin|share", value, re.I)
        # a price, rate or level named in the question is averaged per period, not totalled
        asked_level = re.search(r"\b(price|prices|rate|rates|level|levels|value of|index|temperature|score)\b", low)
        agg = ("avg" if re.search(r"average|mean", low) or ((RATE_LIKE.search(value) or level or asked_level)
                                                            and not re.search(r"total|sum", low))
               else "sum")
        return {"type": "router", "tool": "trend", "args": {"value": value, "freq": freq, "agg": agg}, "reason": "trend"}

    # --- hypothetical scenarios -------------------------------------------------
    pcts = [float(x) for x in _PCT.findall(low)]
    hypothetical = re.search(r"what if|what happens|what would happen|suppose|assum|imagine|if we|scenario|"
                             r"can we (increase|grow|raise|reduce|cut|improve)|could we", low) or (
        # a command to change a column by an amount ("Increase revenue by 10% twice", "Reduce costs by 500"): the same
        # hypothetical, asked in the imperative -- only with a numeric column named and an amount or a multiple
        re.match(r"\s*(?:please\s+|let'?s\s+|now\s+)?(?:increase|raise|grow|boost|reduce|decrease|cut|lower|"
                 r"double|halve|triple)\b", low)
        and (re.search(r"\d", low) or re.search(r"\bdoubl|\bhalv|\btripl", low)) and _numeric_named(df, low))
    if not hypothetical:
        return None
    if re.search(r"\b(budget|ad spend|advertis|marketing spend|spend)\b", low) and "conversion" not in low:
        rank = re.search(r"\b(lowest|worst|weakest|bottom|least)[- ]?(performing)?\b|\b(highest|best|strongest|top)[- ]"
                         r"performing\b", low)
        if rank and pcts:
            return {"type": "router", "tool": "budget_ranked",
                    "args": {"change_pct": direction_of(low) * abs(pcts[0]), "worst": bool(rank.group(1))},
                    "reason": "budget scenario for a ranked group"}
        return None                     # budget scenarios: the planner's own budget_scenario tool
    if re.search(r"open (a |an )?(new |another )|new (store|branch|shop|location)|another (store|branch|shop)", low):
        return _clarify("To estimate a new location I need an assumption about how it would perform. Should I assume "
                        "it performs like the average existing location in that group, or will you give the expected "
                        "figures (for example monthly sales)?",
                        ["like the average existing location", "I will give the figures"], "new location")
    if "conversion" in low:
        if not pcts:
            return _clarify("What conversion rate should I assume (for example, 'from 3% to 5%')?", [], "conversion")
        if len(pcts) == 1 and re.search(r"\bby\s+-?\d", low) and not re.search(r"\bto\s+-?\d", low):
            return _clarify(f"Do you mean the conversion rate rises by {pcts[0]:g}% of its current value (relative), "
                            f"or by {pcts[0]:g} percentage points, or that it becomes {pcts[0]:g}%? For example: "
                            f"'conversion improves from 3% to {pcts[0]:g}%' or 'conversion improves by {pcts[0]:g} "
                            "percentage points'.",
                            [f"{pcts[0]:g}% relative", f"{pcts[0]:g} percentage points", f"becomes {pcts[0]:g}%"],
                            "conversion change size")
        to_rate = pcts[-1] / 100
        from_rate = pcts[0] / 100 if len(pcts) >= 2 else None
        return {"type": "router", "tool": "conversion_change", "args": {"to_rate": to_rate, "from_rate": from_rate},
                "reason": "conversion scenario"}
    direction = direction_of(low)
    cats = [c for c in find_column(df, low) if kind_of(df[c]) == "categorical"]
    if not cats and re.search(r"churn|attrition", low):
        cats = [c for c in df.columns if re.search(r"churn|attrition|left", c.lower()) and kind_of(df[c]) == "categorical"]
    if cats and pcts and not _numeric_named(df, low):
        col = cats[0]
        values = df[col].dropna().astype(str).value_counts()
        positive = next((v for v in values.index if v.lower() in ("yes", "true", "1", "churned", "left")), values.index[-1])
        unit = "points" if re.search(r"percentage points?|\bpp\b|points?\b", low) else \
            "relative" if re.search(r"relative|of the current|of current|proportionally", low) else None
        if unit is None:
            return _clarify(f"Do you mean the {col} rate falls by {pcts[0]:g}% of its current value (relative), or by "
                            f"{pcts[0]:g} percentage points?",
                            [f"{pcts[0]:g}% relative", f"{pcts[0]:g} percentage points"], "rate unit")
        return {"type": "router", "tool": "rate_change",
                "args": {"column": col, "value": positive, "change": direction * pcts[0], "unit": unit},
                "reason": "rate scenario"}
    multi = _several_changes(message, df, roles)
    if multi is not None:
        return multi
    named = _numeric_named(df, low)
    if len(named) == 1:
        # the What-If page's reader decides what the amount is: "doubles" / "2x" (a multiple), "by 500" (an amount),
        # "10% twice" (a repeat), ... -- anything it cannot pin down is asked, never guessed
        from app import scenario_nl as nl
        ch, question = _data_change(nl._normalize(message), named[0], df)  # noqa: SLF001
        if question:
            return _clarify(question, [], "scenario size")
        if ch is not None and "change_pct" not in ch:
            return {"type": "router", "tool": "multi_column_change",
                    "args": {"changes": [ch], "group": roles.get("area") or roles.get("campaign")},
                    "reason": "an amount added to a column, with its scope stated"}
        if ch is not None and not pcts:
            pcts, direction = [abs(ch["change_pct"])], (1 if ch["change_pct"] > 0 else -1)
    if pcts and len(named) > 1:
        # one amount, several columns ("revenue and cost increase by 10%"): never change only the first one named
        group = roles.get("area") or roles.get("campaign")
        stated = re.findall(r"(?<![\w.])\d+(?:\.\d+)?", low)
        if len(set(pcts)) == 1 and len(stated) == len(pcts) and re.search(r"\band\b|\bboth\b|,", low) and not re.search(
                r"\b(?:happen|happens|effect|impact|affect)\b|\bon (?:the )?\w+$", low):
            return {"type": "router", "tool": "multi_column_change",
                    "args": {"changes": [{"column": c, "change_pct": direction * abs(pcts[0])} for c in named],
                             "group": group},
                    "reason": "one percentage change applied to each column named"}
        return _clarify(f"Which column should change by {pcts[0]:g}%? The question names " +
                        ", ".join(f"`{c}`" for c in named) + ".", named, "scenario column")
    if pcts and named:
        group = roles.get("area") or roles.get("campaign")
        return {"type": "router", "tool": "column_change",
                "args": {"column": named[0], "change_pct": direction * abs(pcts[0]), "group": group},
                "reason": "percentage-change scenario"}
    if pcts:
        return _clarify("Which value should change by that percentage?", numeric, "scenario column")
    if named:
        return _clarify(f"By how much should {named[0]} change? Give a percentage, for example 10%.", [], "scenario size")
    return None


_EACH = re.compile(r"\b(?:each|every)\s+(?!of\b)\w+|\bper (?:record|row|entry|line)\b|\bapiece\b|\bacross the board\b")
_TOTAL = re.compile(r"\bin total\b|\boverall\b|\baltogether\b|\bcombined\b|\bin aggregate\b|\bacross all\b")


def _amount_scope(text: str, column: str) -> str | None:
    """Whether an amount ("by 500") is meant for each record or for the column's total -- only when the words say so.
    A bare "total" counts unless the column's own name has the word (total_bill: "total bill" names the column)."""
    each, total = bool(_EACH.search(text)), bool(_TOTAL.search(text))
    if not total and "total" not in str(column).lower():
        total = bool(re.search(r"\btotal\b", text))
    return "each" if each and not total else "total" if total and not each else None


def _data_change(clause: str, column: str, df: pd.DataFrame) -> tuple[dict | None, str | None]:
    """One clause's change to one data column, read with the What-If page's reader: (change, None), (None, question)
    or (None, None) when the clause states no change this path handles (percentage points stay with the caller)."""
    from app import scenario_nl as nl
    amt = nl._amount(clause)                                        # noqa: SLF001
    if amt is None or amt["kind"] == "pp":
        return None, None
    k, v = amt["kind"], amt["value"]
    if k == "pct":
        return {"column": column, "change_pct": float(v)}, None
    if k == "repeat":
        return None, nl.repeat_question(column, v, amt["times"])
    if k == "unclear_multiple":
        return None, (f"“{v:g}x” for {column} has more than one reading. Should it become {v:g} times its current value, "
                      f"or a fraction of it (for example “halves” or “down 50%”)?")
    if k == "conflict":
        return None, f"Should {column} go up or down by {abs(v):g}%? The sentence says both."
    total = float(pd.to_numeric(df[column], errors="coerce").sum())
    scope = _amount_scope(clause, column)
    if k == "set":
        if scope == "total":
            return {"column": column, "absolute": float(v) - total, "scope": "total"}, None
        return None, (f"Should the total of {column} become {v:,.10g} (it is {total:,.10g} now), or should each record "
                      f"be set to {v:,.10g}? Say for example “total {column} to {v:,.10g}”.")
    if scope is None:
        return None, (f"Should {column} change by {v:+,.10g} on each record, or by {v:+,.10g} in total (spread over the "
                      f"records in proportion to their values)? Say “on each record” or “in total”.")
    return {"column": column, "absolute": float(v), "scope": scope}, None


def _several_changes(message: str, df: pd.DataFrame, roles: dict) -> dict | None:
    """"What if revenue increases by 10% while cost increases by 5%": one change per clause, each paired with the one
    column its clause names, applied once each (analyst/scenario.multi_column_change). The clause reader is the
    What-If page's own (scenario_nl), so a sentence means the same thing in both places. None when the sentence has
    fewer than two changes; a question when a change cannot be paired with exactly one column, is not a percentage,
    or contradicts another change to the same column -- never one change applied and the other dropped."""
    from app import scenario_nl as nl
    t = nl._normalize(message)                                      # noqa: SLF001 - one shared reader
    clauses = [c for c in nl._split_clauses(t) if re.search(r"\d|\bdoubl|\bhalv|\btripl", c)]  # noqa: SLF001
    if len(clauses) < 2:
        return None
    changes, unclear, last, last_dir = [], [], None, None
    for c in clauses:
        cols = _numeric_named(df, c)
        if nl._amount(c) is None and not (last_dir and len(cols) == 1):  # noqa: SLF001
            continue
        if not cols and last is not None:
            cols = [last]          # "revenue up 10% and down 5%": the second clause is about the same column
        last = cols[0] if len(cols) == 1 else None
        if nl._direction(c):                                        # noqa: SLF001
            last_dir = "increase" if nl._direction(c) > 0 else "decrease"  # noqa: SLF001
        elif last_dir and len(cols) == 1:
            c = f"{last_dir} {c}"  # "revenue up 10% and cost by 500": the verb carries over to the second column
        if len(cols) != 1:
            unclear.append(f"“{c.strip()}” names " + ("no numeric column" if not cols else
                                                       "several columns: " + ", ".join(f"`{x}`" for x in cols)))
            continue
        ch, question = _data_change(c, cols[0], df)
        if question:
            unclear.append(question)
            continue
        if ch is None:
            unclear.append(f"“{c.strip()}” gives no change I can apply to `{cols[0]}` (give a %, or an amount with “on "
                           f"each record” or “in total”)")
            continue
        prev = next((x for x in changes if x["column"] == cols[0]), None)
        if prev is not None and prev != ch:
            unclear.append(f"`{cols[0]}` is changed twice ({scenario.change_label(prev)} and {scenario.change_label(ch)})")
            continue
        if prev is None:
            changes.append(ch)
    if unclear:
        return _clarify("I can apply only changes I can read exactly, so nothing has been applied yet. "
                        + " ".join(u if u[-1:] in ("?", ".") or u.endswith("”.") else u[:1].upper() + u[1:] + "."
                                   for u in unclear), [],
                        "several changes")
    if len(changes) < 2:
        return None
    return {"type": "router", "tool": "multi_column_change",
            "args": {"changes": changes, "group": roles.get("area") or roles.get("campaign")},
            "reason": "several percentage changes at once"}


def run(plan: dict, df: pd.DataFrame, memory: dict, filename: str | None = None) -> dict:
    t, a = plan["tool"], plan["args"]
    from app.analyst import tools as _tools
    if t == "trend" and a.get("agg") != "count":
        _tools.role_check(df, a.get("value"), a.get("agg", "sum"))
    elif t in ("outliers", "column_change", "rate_change") and a.get("column"):
        _tools.role_check(df, a["column"], "mean")      # an identifier has no distribution, total or level to change
    elif t == "multi_column_change":
        for ch in a["changes"]:
            _tools.role_check(df, ch["column"], "mean")
    if t == "understand":
        return overview.understand(df, filename)
    if t == "missing_values":
        return overview.missing_values(df)
    if t == "outliers":
        return overview.outliers(df, a.get("column"))
    if t == "patterns":
        return overview.patterns(df)
    if t == "trend":
        return overview.trend(df, a["value"], date=a.get("date"), freq=a.get("freq", "M"), agg=a.get("agg", "sum"))
    if t == "drivers":
        return overview.drivers(df, a["group_column"], a["group"], a.get("outcome"))
    if t == "column_change":
        return scenario.column_change(df, a["column"], a["change_pct"], memory, a.get("group"))
    if t == "multi_column_change":
        return scenario.multi_column_change(df, a["changes"], a.get("group"))
    if t == "budget_ranked":
        from app.analyst import business
        perf = business.performance(df)
        ranked = perf["ranking"]
        if not ranked:
            raise Insufficient("No group has enough rows to rank performance.")
        focus = ranked[-1] if a["worst"] else ranked[0]
        r = business.budget_scenario(df, a["change_pct"], perf["group_column"], focus)
        r["chosen_by"] = (f"{focus} is the {'lowest' if a['worst'] else 'highest'}-performing {perf['group_column']} by "
                          f"{perf['ranking_metric']} (ranking: {', '.join(ranked)})")
        return r
    if t == "conversion_change":
        return scenario.conversion_change(df, a["to_rate"], a.get("from_rate"))
    if t == "rate_change":
        return scenario.rate_change(df, a["column"], a["value"], a["change"], a["unit"])
    raise Insufficient(f"Unknown routed tool '{t}'.")
