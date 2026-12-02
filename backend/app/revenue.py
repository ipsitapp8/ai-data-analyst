"""Revenue for a dataset that records no revenue column, worked out record by
record from the quantity, unit price and (when it can be read) discount.

The result is a formula in the metric language, e.g.
    sum("Quantity" * "UnitPrice" * (1 - or0("Discount")))
so every figure -- totals, periods, segments, the independent recomputation --
comes from the same row-by-row arithmetic. An average price is never multiplied
by a total quantity: that is a different number whenever prices differ between
lines of different sizes.

Which column is which is read from the column names and checked against the
values. Anything that cannot be told apart (two price columns, a discount that
could be a rate or an amount) is either asked about or left out and named; a
column is never guessed into the calculation.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import pandas as pd

from app import metric_engine as me
from app.scenarios import RECORD_TOLERANCE

_ASKS = re.compile(r"\b(?:revenue|turnover|takings|gmv|sales)\b(?!\s+(?:rep|reps|representatives?|persons?|people|team|channel|"
                   r"staff|agent|agents|manager|volume|quantity|units|count|region|territory)\b)", re.IGNORECASE)
_COUNTED = re.compile(r"\b(?:number|count|volume|quantity|units)\s+of\s+(?:sales|units)\b|\bunits?\s+sold\b|\bsales\s+(?:volume|count)\b",
                      re.IGNORECASE)
# Columns that already record what each record came to.
_RECORDED = ("revenue", "total_revenue", "net_revenue", "gross_revenue", "sales", "total_sales", "net_sales", "gross_sales",
             "sales_amount", "sales_value", "sale_amount", "turnover", "line_total", "line_amount", "total_price",
             "total_amount", "transaction_amount", "order_value", "amount")
_NOT_AMOUNT = {"quantity", "qty", "units", "unit", "price", "count", "volume", "target", "forecast", "budget", "quota", "tax",
               "cost", "rep", "id", "code", "rank", "growth", "pct", "percent", "rate", "share", "per", "channel"}
_QUANTITY = {"quantity", "qty", "units"}
_NOT_QUANTITY = {"price", "cost", "stock", "inventory", "reorder", "return", "returned", "returns", "min", "max", "per",
                 "available", "hand", "weight", "capacity", "discount", "target", "forecast", "budget", "refunded", "id", "code"}
_NOT_PRICE = {"cost", "total", "subtotal", "list", "msrp", "rrp", "original", "competitor", "avg", "average", "mean", "min",
              "max", "diff", "difference", "change", "index", "ratio", "margin", "id", "code", "band", "tier", "category"}
_CHARGED = {"unit", "selling", "sale", "sold", "item", "each", "unitprice", "discounted", "final", "net", "paid", "charged"}
_ALREADY_NET = {"discounted", "net", "final", "paid", "charged"}
_NOT_DISCOUNT = {"code", "price", "flag", "type", "id", "name", "reason", "applied"}
_EXTRAS = {"tax": "tax", "vat": "tax", "shipping": "shipping", "freight": "shipping", "fee": "fees", "fees": "fees"}


@dataclass
class Revenue:
    formula: str = ""
    label: str = ""
    columns: list[str] = field(default_factory=list)
    quantity: str | None = None
    price: str | None = None
    discount: str | None = None          # the discount column, when it is part of the calculation
    recorded: str | None = None          # the recorded amount column, when one is used instead of a calculation
    assumptions: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    problem: str = ""                    # why revenue cannot be worked out without being told which columns to use

    @property
    def ok(self) -> bool:
        return bool(self.formula) and not self.problem

    @property
    def notes(self) -> list[str]:
        return [*self.assumptions, *self.caveats]


def asks_revenue(question: str) -> bool:
    """Whether a question is about money taken from sales (not about how many units were sold)."""
    return bool(_ASKS.search(question or "")) and not _COUNTED.search(question or "")


def words(name: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", str(name))]


def is_amount_column(name: str) -> bool:
    """Whether a column's name says it holds revenue itself (not a price, a count or a person that mentions sales)."""
    parts = set(words(name))
    return bool(parts & {"revenue", "sale", "sales", "turnover", "gmv"}) and not parts & _NOT_AMOUNT


def _numbers(df: pd.DataFrame, column: str) -> pd.Series:
    series = pd.to_numeric(df[column], errors="coerce").astype("float64")
    return series.where(series.abs() != math.inf)


def for_question(df: pd.DataFrame, profile: dict, question: str) -> Revenue | None:
    """derive() for a question that asks about revenue; None for any other question, and when nothing is derivable."""
    if not asks_revenue(question):
        return None
    out = derive(df, [c["name"] for c in profile.get("columns", []) if c.get("kind") == "numeric"])
    if out is not None and out.ok and out.price and re.search(r"\b(?:average|mean)\b", question, re.IGNORECASE):
        out.formula = "avg(" + out.formula[len("sum("):]
        out.label = f"Average {out.label[0].lower()}{out.label[1:]} per record"
    return out


def derive(df: pd.DataFrame, numeric: list[str]) -> Revenue | None:
    """How revenue can be had from these columns: a recorded amount, a record-by-record calculation, a reason it
    cannot be decided, or None when there is nothing to work it out from."""
    numeric = [c for c in numeric if c in df.columns]
    named = {c: set(words(c)) for c in numeric}
    normal = {c: "_".join(words(c)) for c in numeric}
    quantities = [c for c in numeric if (named[c] & _QUANTITY or {"unit", "sold"} <= named[c]) and not named[c] & _NOT_QUANTITY]
    prices = [c for c in numeric if named[c] & {"price", "unitprice"} and not named[c] & _NOT_PRICE and c not in quantities]
    out = Revenue()

    recorded = sorted((c for c in numeric if normal[c] in _RECORDED
                       or (named[c] & {"revenue", "sales", "turnover"} and not named[c] & _NOT_AMOUNT)),
                      key=lambda c: _RECORDED.index(normal[c]) if normal[c] in _RECORDED else 0)
    if recorded:
        best = [c for c in recorded if normal[c] != "amount"] or recorded
        if len(best) > 1:
            out.problem = (f"More than one column records an amount ({', '.join(best)}). Name the one that is revenue.")
            out.columns = best
            return out
        column = best[0]
        out.recorded, out.columns = column, [column]
        out.formula, out.label = f"sum({me.quote_column(column)})", f"Revenue ({column})"
        out.assumptions.append(f"Revenue is read from the recorded amounts in '{column}'.")
        if len(quantities) == 1 and len(prices) == 1:
            product = _numbers(df, quantities[0]) * _numbers(df, prices[0])
            both = product.notna() & _numbers(df, column).notna()
            total, kept = math.fsum(product[both]), math.fsum(_numbers(df, column)[both])
            if abs(total - kept) > RECORD_TOLERANCE * max(abs(kept), 1.0):
                out.caveats.append(f"'{quantities[0]}' × '{prices[0]}' gives {total:,.2f} where '{column}' records {kept:,.2f} on "
                                   "the same rows (discounts, taxes or list prices could explain this). The recorded amounts are used.")
        return out

    if not quantities or not prices:
        return None
    exact = [c for c in quantities if normal[c] in ("quantity", "qty")]
    if len(quantities) > 1 and len(exact) != 1:
        out.problem = (f"More than one column could be the quantity sold ({', '.join(quantities)}), so revenue cannot be worked "
                       "out without being told which. Name the quantity and price columns, or define revenue as a metric.")
        out.columns = quantities
        return out
    quantity = exact[0] if exact else quantities[0]
    charged = [c for c in prices if named[c] & _CHARGED]
    net = [c for c in charged if named[c] & _ALREADY_NET]
    choice = net if len(net) == 1 else charged if charged else prices
    if len(choice) != 1:
        out.problem = (f"More than one column could be the price charged for one unit ({', '.join(choice)}), so revenue cannot "
                       "be worked out without being told which. Name the price column, or define revenue as a metric.")
        out.columns = choice
        return out
    price = choice[0]
    q, p = _numbers(df, quantity), _numbers(df, price)
    if not named[price] & _CHARGED:
        both = q.notna() & p.notna() & (q > 0)
        linked = q[both].rank().corr(p[both].rank()) if both.sum() >= 10 else float("nan")
        if linked > 0.5:
            out.problem = (f"'{price}' rises with '{quantity}', so it may be the total of each line rather than the price of one "
                           "unit. Say which it is by defining revenue as a metric.")
            out.columns = [quantity, price]
            return out
        out.assumptions.append(f"'{price}' is read as the price of one unit.")
    out.quantity, out.price = quantity, price
    others = [c for c in prices if c != price]
    if others:
        out.assumptions.append(f"'{price}' is used as the price charged; {', '.join(others)} not used.")

    expression = f"{me.quote_column(quantity)} * {me.quote_column(price)}"
    gross = False
    discounts = [c for c in df.columns if set(words(c)) & {"discount", "discounts", "markdown", "rebate"}
                 and not set(words(c)) & _NOT_DISCOUNT and c in numeric and c != price]
    if named[price] & {"discounted"} or (discounts and named[price] & _ALREADY_NET):
        if discounts:
            out.assumptions.append(f"'{price}' already reflects the discount, so {', '.join(discounts)} is not applied again.")
    elif len(discounts) > 1:
        gross = True
        out.caveats.append(f"Discounts are NOT applied: more than one column could hold them ({', '.join(discounts)}).")
    elif discounts:
        applied = _discount(df, discounts[0], q * p)
        if applied[0] is None:
            gross = True
            out.caveats.append(f"Discounts are NOT applied: {applied[1]}")
        else:
            out.discount = discounts[0]
            expression = applied[0](expression)
            out.assumptions.append(applied[1])
            blank = int((_numbers(df, discounts[0]).isna() & q.notna() & p.notna()).sum())
            if blank:
                out.caveats.append(f"{blank:,} row(s) have a blank '{discounts[0]}'; they are read as having no discount.")
    out.columns = [c for c in (quantity, price, out.discount) if c]
    out.formula = f"sum({expression})"
    parts = f"{quantity} × {price}" + (f", less {out.discount}" if out.discount else "")
    out.label = f"{'Gross revenue before discounts' if gross else 'Revenue'} ({parts})"
    out.assumptions.insert(0, f"No column records revenue, so it is calculated for each record as {parts}, then added up.")

    negative = (q < 0) & p.notna()
    if negative.any():
        value = math.fsum((q * p)[negative])
        out.caveats.append(f"{int(negative.sum()):,} row(s) have a negative '{quantity}' (returns or cancellations), worth "
                           f"{value:,.2f} before any discount; revenue is net of them.")
    for count, what in ((int((p < 0).sum()), "a negative"), (int((p == 0).sum()), "a zero")):
        if count:
            out.caveats.append(f"{count:,} row(s) have {what} '{price}'; they are included as recorded.")
    unpriced = int((q.isna() | p.isna()).sum())
    if unpriced:
        out.caveats.append(f"{unpriced:,} row(s) lack a '{quantity}' or a '{price}' and are not in revenue.")
    extras = sorted(c for c in numeric if set(words(c)) & set(_EXTRAS) and c not in out.columns)
    if extras:
        out.caveats.append(f"{', '.join(extras)} {'is' if len(extras) == 1 else 'are'} not added to or taken from revenue: "
                           "tax, shipping and fees are not part of this calculation.")
    else:
        out.caveats.append("Tax, shipping and fees are not part of this calculation: it is the value of the goods on each record.")
    return out


def _discount(df: pd.DataFrame, column: str, gross: pd.Series):
    """(a function applying the discount to the expression, the assumption made) or (None, why it cannot be read)."""
    values = _numbers(df, column)
    present = values.dropna()
    name = set(words(column)) | ({"percent"} if "%" in column else set())
    quoted = f"or0({me.quote_column(column)})"
    if present.empty:
        return None, f"'{column}' has no values."
    low, high = float(present.min()), float(present.max())
    if low < 0:
        return None, f"'{column}' has negative values, so how it applies cannot be told."
    if name & {"amount", "value", "amt"}:
        over = ((values > gross.abs() + 1e-9) & gross.notna()).mean()
        if over > 0.01:
            return None, (f"'{column}' is larger than quantity × price on {over:.0%} of rows, so it is not an amount taken off "
                          "each line.")
        return (lambda e: f"{e} - {quoted}",
                f"'{column}' is read as an amount of money taken off each line (not off each unit).")
    if high <= 1:
        return (lambda e: f"{e} * (1 - {quoted})",
                f"'{column}' is read as the fraction taken off each line (0.10 means 10%).")
    if name & {"pct", "percent", "percentage", "rate"} and high <= 100:
        return (lambda e: f"{e} * (1 - {quoted} / 100)",
                f"'{column}' is read as the percentage taken off each line (10 means 10%).")
    return None, (f"'{column}' runs from {low:g} to {high:g}, which could be percentages or amounts of money. Define revenue "
                  "as a metric to say which.")
