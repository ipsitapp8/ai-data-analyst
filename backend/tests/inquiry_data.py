"""Synthetic datasets with structure planted on purpose, shared by the investigation-engine tests. Each generator
says what was planted, so a test can compare the engine with a figure computed here or in the test itself."""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUPS = ["group A", "group B", "group C", "group D", "group E"]
PARENT = ["some high school", "high school", "some college", "associate's degree", "bachelor's degree", "master's degree"]


def education(n: int = 500, seed: int = 7) -> pd.DataFrame:
    """No date column. Planted: standard lunch +8, completed preparation +5 (all scores) and +3 more on writing,
    group E +5, group A -3, male +4 on math and -4 on reading. Parental education is noise."""
    r = np.random.default_rng(seed)
    gender = r.choice(["female", "male"], n)
    race = r.choice(GROUPS, n, p=[.09, .19, .32, .26, .14])
    parent = r.choice(PARENT, n)
    lunch = r.choice(["standard", "free/reduced"], n, p=[.65, .35])
    prep = r.choice(["none", "completed"], n, p=[.64, .36])
    base = (r.normal(62, 12, n) + 8 * (lunch == "standard") + 5 * (prep == "completed") + 5 * (race == "group E")
            - 3 * (race == "group A"))
    math = np.clip(base + 4 * (gender == "male") + r.normal(0, 6, n), 0, 100).round()
    reading = np.clip(base - 4 * (gender == "male") + 3 + r.normal(0, 6, n), 0, 100).round()
    writing = np.clip(reading + r.normal(0, 4, n) + 3 * (prep == "completed"), 0, 100).round()
    return pd.DataFrame({"gender": gender, "race/ethnicity": race, "parental level of education": parent, "lunch": lunch,
                         "test preparation course": prep, "math score": math.astype(int), "reading score": reading.astype(int),
                         "writing score": writing.astype(int)})


def sales(dated: bool = True, n: int = 900, seed: int = 3) -> pd.DataFrame:
    """Eighteen months of orders. Planted: revenue in the West halves from April 2025; profit falls as discount rises."""
    r = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", "2025-06-30")
    df = pd.DataFrame({
        "order_date": days[r.integers(0, len(days), n)].strftime("%Y-%m-%d"), "order_id": [f"O{i}" for i in range(n)],
        "customer_id": [f"C{i}" for i in r.integers(0, 200, n)], "region": r.choice(["North", "South", "West"], n),
        "product": r.choice(["A", "B", "C", "D"], n), "channel": r.choice(["web", "store"], n),
        "units": r.integers(1, 20, n), "discount": r.choice([0, 0.05, 0.1, 0.2], n)})
    df["revenue"] = (df.units * r.normal(50, 5, n)).round(2)
    df["cost"] = (df.revenue * (0.55 + df.discount) + r.normal(0, 10, n)).round(2)
    df["profit"] = (df.revenue - df.cost).round(2)
    df.loc[(df.region == "West") & (df.order_date >= "2025-04-01"), "revenue"] *= 0.5
    return df if dated else df.drop(columns="order_date")


def employees(n: int = 400, seed: int = 4) -> pd.DataFrame:
    """Planted: Operations is 8 points less productive; each training hour adds 0.3."""
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "employee_id": [f"E{i}" for i in range(n)], "department": r.choice(["Ops", "Sales", "IT", "HR"], n),
        "tenure_years": r.integers(0, 20, n), "training_hours": r.integers(0, 60, n), "overtime_hours": r.integers(0, 30, n),
        "attrition": r.choice(["yes", "no"], n, p=[.2, .8])})
    df["productivity"] = (60 + df.training_hours * .3 - (df.department == "Ops") * 8 + r.normal(0, 6, n)).round(1)
    df["salary"] = (40000 + df.tenure_years * 1500 + r.normal(0, 4000, n)).round(0)
    return df


def confounded(n: int = 800, seed: int = 11) -> pd.DataFrame:
    """`coaching` looks helpful only because coached students mostly come from the strong school; within a school it
    makes no difference."""
    r = np.random.default_rng(seed)
    school = r.choice(["north", "south"], n)
    coached = np.where(r.random(n) < np.where(school == "north", 0.8, 0.2), "yes", "no")
    score = 60 + 15 * (school == "north") + r.normal(0, 6, n)
    return pd.DataFrame({"school": school, "coaching": coached, "score": score.round(1)})


def simpson(seed: int = 12) -> pd.DataFrame:
    """Within every ward, more nurses go with higher recovery; pooled, the relationship is negative."""
    r = np.random.default_rng(seed)
    rows = []
    for ward, nurses, recovery in (("general", 5, 80), ("surgical", 15, 60), ("critical", 25, 40)):
        x = r.normal(nurses, 2, 150)
        y = recovery + 1.2 * (x - nurses) + r.normal(0, 2, 150)
        rows += [{"ward": ward, "nurses": a, "recovery": b} for a, b in zip(x.round(2), y.round(2))]
    return pd.DataFrame(rows)


def interacting(n: int = 600, seed: int = 13) -> pd.DataFrame:
    """The new layout adds 12 to sales on mobile and nothing on desktop."""
    r = np.random.default_rng(seed)
    layout, device = r.choice(["old", "new"], n), r.choice(["desktop", "mobile"], n)
    value = 100 + 12 * ((layout == "new") & (device == "mobile")) + r.normal(0, 8, n)
    return pd.DataFrame({"layout": layout, "device": device, "basket": value.round(2)})


def noise(n: int = 400, seed: int = 21) -> pd.DataFrame:
    """Nothing is related to anything."""
    r = np.random.default_rng(seed)
    return pd.DataFrame({"team": r.choice(["red", "blue", "green"], n), "shift": r.choice(["day", "night"], n),
                         "site": r.choice(["x", "y", "z"], n), "age": r.integers(20, 60, n), "output": r.normal(50, 10, n).round(2)})


def funnel(n: int = 600, seed: int = 5) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    signed = (r.random(n) < .6).astype(int)
    cart = (signed * (r.random(n) < .5)).astype(int)
    bought = (cart * (r.random(n) < .4)).astype(int)
    return pd.DataFrame({"user_id": [f"U{i}" for i in range(n)], "source": r.choice(["ads", "seo", "email"], n),
                         "visited": np.ones(n, int), "signed_up": signed, "added_to_cart": cart, "purchased": bought})


def by_wording(hypotheses: list[dict]) -> dict[str, dict]:
    """Hypotheses keyed by the sentence they were proposed with. A tested one is displayed as the claim its test
    measured, and quotes that sentence among its reasons; an untested one is displayed as the sentence itself."""
    out = {}
    for h in hypotheses:
        quoted = [r.split("“", 1)[1].rsplit("”", 1)[0] for r in h.get("reasons") or [] if r.startswith("Proposed as: “")]
        out[quoted[0] if quoted else h["statement"]] = h
    return out


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()
