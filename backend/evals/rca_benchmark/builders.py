"""Benchmark tables that are assembled rather than read as they are. Every one is seeded and reproducible.

market  real daily prices of several funds, stacked with a symbol column (skipped when the files are absent)
pnl     a synthetic department profit-and-loss table: no real finance statement is available
custom  a synthetic table whose column names belong to no known domain
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import cases


def market() -> pd.DataFrame | None:
    files = [p for p in sorted(cases.MARKET.glob("*.csv")) if p.stem.isalpha() and p.stem.isupper()]
    if not files:
        return None
    return pd.concat([pd.read_csv(p).assign(symbol=p.stem) for p in files], ignore_index=True)


def pnl() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    rows = []
    for month in pd.date_range("2023-01-01", "2024-12-01", freq="MS"):
        for i, department in enumerate(["Sales", "Marketing", "Operations", "Support", "Research"]):
            revenue = 90000 + 25000 * i + 800 * (month.month in (11, 12)) * 20 + rng.normal(0, 4000)
            expenses = revenue * (0.62 + 0.04 * i) + rng.normal(0, 2500)
            if department == "Marketing" and month >= pd.Timestamp("2024-12-01"):
                expenses *= 1.35
            budget = (90000 + 25000 * i) * (0.62 + 0.04 * i)
            profit = revenue - expenses
            rows.append((month.date().isoformat(), department, round(revenue, 2), round(expenses, 2), round(budget, 2),
                         round(profit, 2), round(profit * 0.8 + rng.normal(0, 1500), 2)))
    return pd.DataFrame(rows, columns=["month", "department", "revenue", "expenses", "budget", "profit", "cash_flow"])


def custom() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 600
    kind = rng.choice(["aster", "briar", "cobalt"], n)
    zone = rng.choice(["inner", "outer"], n)
    flux = rng.gamma(4, 12, n).round(2)
    score = (40 + 0.35 * flux + 6 * (kind == "cobalt") + rng.normal(0, 6, n)).round(2)
    when = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D")
    return pd.DataFrame({"logged_on": when.date.astype(str), "ref_code": rng.integers(1000, 1012, n), "kind": kind,
                         "zone": zone, "flux": flux, "score_x": score})


def path_for(key: str, source, folder: Path) -> Path | None:
    if isinstance(source, Path):
        return source if source.exists() else None
    frame = {"market": market, "pnl": pnl, "custom": custom}[source]()
    if frame is None:
        return None
    out = folder / f"{key}.csv"
    frame.to_csv(out, index=False)
    return out
