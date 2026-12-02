"""Measures a question can ask for that no column records, worked out from the columns that do.

Prices:   a return is the change from one record of an asset to the next, in date order; a drawdown is how far a price
          stands below the highest price the asset had reached by then.
Budgets:  a variance is the actual figure minus the budgeted one.

Each definition is stored on the plan, so a retried or followed-up investigation and the independent recomputation of
the headline figures work it out the same way from the file. Revenue has its own module (app.revenue / money).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.inquiry.catalog import Catalog

# plan targets that are not a figure per record, summarised by app.inquiry.special
SPECIAL_KINDS = ("count", "market", "variance", "entity")
RETURN = "daily return"
DRAWDOWN = "drawdown"
_ASSET_WORDS = {"symbol", "ticker", "asset", "stock", "security", "fund", "instrument", "scrip", "isin"}
_ASKS_RETURN = re.compile(r"\breturns?\b|\breturned\b", re.IGNORECASE)
_ASKS_VOLATILITY = re.compile(r"\bvolatil\w*|\brisk(?:y|ier|iest)?\b|\bfluctuat\w*", re.IGNORECASE)
_ASKS_DRAWDOWN = re.compile(r"\bdraw ?downs?\b|\bpeak[- ]to[- ]trough\b|\b(?:fell|fall|drop|dropped|declined?|down)\b.{0,30}"
                            r"\b(?:from|off|below) (?:its|their|the) (?:peak|high|top)\b", re.IGNORECASE)


@dataclass
class Market:
    price: str
    date: str
    asset: str | None
    spacing: str          # "daily", "weekly", ... : what one step between records is


def market(df: pd.DataFrame, catalog: Catalog) -> Market | None:
    """The columns of a price history: a closing (or only) price, a date, and the column naming the asset when there are
    several. None for any other table: "returns" in a shop's records are goods sent back."""
    prices = [m for m in catalog.measures if "close" in catalog.col(m).tokens]
    prices = [p for p in prices if "adj" in catalog.col(p).tokens] or prices
    assets = [d for d in catalog.dimensions if set(catalog.col(d).tokens) & _ASSET_WORDS]
    if not prices:
        named = [m for m in catalog.measures if {"price", "nav"} & set(catalog.col(m).tokens)]
        if not (len(named) == 1 and assets and set(catalog.col(assets[0]).tokens) & {"symbol", "ticker", "fund", "isin"}):
            return None
        prices = named
    if len(prices) != 1 or not catalog.dates:
        return None
    date, asset = catalog.dates[0], assets[0] if assets else None
    keys = [asset, date] if asset else [date]
    if df.duplicated(keys).mean() > 0.01:
        return None                       # several records for one asset and date: not a price history
    when = pd.to_datetime(df[date], errors="coerce", format="mixed")
    steps = pd.Series(sorted(when.dropna().unique())).diff().dropna()
    if steps.empty:
        return None
    days = float(steps.median() / pd.Timedelta(days=1))
    spacing = "daily" if days <= 4 else "weekly" if days <= 10 else "monthly" if days <= 45 else "per record"
    return Market(prices[0], date, asset, spacing)


def asks(question: str) -> str | None:
    """"drawdown", "volatility" or "return" when the question asks for one of them, else None."""
    if _ASKS_DRAWDOWN.search(question):
        return "drawdown"
    if _ASKS_VOLATILITY.search(question):
        return "volatility"
    if _ASKS_RETURN.search(question):
        return "return"
    return None


def calculation(found: Market, what: str) -> dict:
    """How the column is worked out, as stored on the plan."""
    per = f", separately for each {found.asset}" if found.asset else ""
    if what == "drawdown":
        return {"column": DRAWDOWN, "derive": "drawdown", "price": found.price, "date": found.date, "asset": found.asset,
                "label": f"{DRAWDOWN} (%)", "inputs": [c for c in (found.price, found.date, found.asset) if c],
                "notes": [f"Drawdown is how far '{found.price}' stands below the highest '{found.price}' reached up to that "
                          f"date, in percent{per}. The first date in the file is where the record of highs begins."]}
    return {"column": RETURN, "derive": "return", "price": found.price, "date": found.date, "asset": found.asset,
            "label": f"{RETURN} (%)", "inputs": [c for c in (found.price, found.date, found.asset) if c],
            "notes": [f"{'Daily' if found.spacing == 'daily' else 'Each'} return is the percentage change in "
                      f"'{found.price}' from the record before, in '{found.date}' order{per}"
                      + ("." if found.spacing == "daily" else f"; records here are {found.spacing}.")
                      + " Dividends and splits are only reflected if the prices already include them."]}


def derive(df: pd.DataFrame, calculated: dict) -> pd.Series:
    """The calculated column, in the frame's own row order. Blank where there is nothing to compare with."""
    price = pd.to_numeric(df[calculated["price"]], errors="coerce")
    price = price.where(price > 0)
    when = pd.to_datetime(df[calculated["date"]], errors="coerce", format="mixed")
    keys = df[calculated["asset"]].astype(str) if calculated.get("asset") else pd.Series("", index=df.index)
    work = pd.DataFrame({"k": keys, "d": when, "p": price}).dropna(subset=["d", "p"]).sort_values(["k", "d"], kind="stable")
    grouped = work.groupby("k", sort=False)["p"]
    if calculated["derive"] == "drawdown":
        values = (work["p"] / grouped.cummax() - 1) * 100
    else:
        values = (work["p"] / grouped.shift(1) - 1) * 100
    out = pd.Series(np.nan, index=df.index, dtype=float)
    out.loc[values.index] = values
    return out


@dataclass
class Variance:
    actual: str
    budget: str


def budget_columns(catalog: Catalog) -> Variance | None:
    """(actual, budget) when the dataset records exactly one budget figure and one actual spend or revenue to hold
    against it."""
    budgets = [m for m in catalog.measures if {"budget", "budgeted", "plan", "planned", "target"} & set(catalog.col(m).tokens)]
    if len(budgets) != 1:
        return None
    others = [m for m in catalog.measures if m != budgets[0] and catalog.col(m).kind == "numeric"]
    for words in ({"actual"}, {"expense", "spend", "cost", "expenditure"}, {"revenue", "sale"}):
        fits = [m for m in others if words & set(catalog.col(m).tokens)]
        if len(fits) == 1:
            return Variance(fits[0], budgets[0])
    return None


_ASKS_VARIANCE = re.compile(r"\bvariance\b.*\bbudget|\bbudget\w*\b.*\bvariance|\b(?:over|under|above|below|against|versus|vs)"
                            r"[- ]budget\b|\bover[- ]?spen[dt]\w*|\bunder[- ]?spen[dt]\w*|\bbudget (?:gap|overrun)", re.IGNORECASE)


def asks_variance(question: str) -> bool:
    return bool(_ASKS_VARIANCE.search(question))
