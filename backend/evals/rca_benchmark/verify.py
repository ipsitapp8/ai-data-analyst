"""Recompute the figures in benchmark answers from the CSV files, independently of Silt.

    python backend/evals/rca_benchmark/run.py --json results.json
    python backend/evals/rca_benchmark/verify.py results.json

Nothing here imports the application: every expected figure is worked out with pandas, NumPy and SciPy from the file
that was uploaded, and has to appear in the headline of the answer at the precision the headline prints it. A name
(the highest group, the direction of a change) has to appear as well. It checks the answers listed below, not every
answer the benchmark produces.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def numbers(text: str) -> list[tuple[float, int]]:
    """Every figure printed in a sentence, with the number of decimals it was printed to."""
    out = []
    for raw in NUMBER.findall(text):
        plain = raw.replace(",", "")
        out.append((float(plain), len(plain.split(".")[1]) if "." in plain else 0))
    return out


def shown(text: str, value: float) -> bool:
    return any(abs(n - value) <= 0.5 * 10 ** -d + 1e-9 * abs(value) for n, d in numbers(text))


# ------------------------------------------------------------------ independent calculations --

def top(df: pd.DataFrame, group: str, column: str, how: str = "mean", low: bool = False):
    g = getattr(df.groupby(group)[column], how)()
    name = g.idxmin() if low else g.idxmax()
    return name, float(g[name])


def ranked(df, group, column, how="mean", scale=1.0):
    name, value = top(df, group, column, how)
    rest = df.loc[df[group] != name, column].mean() * scale
    return [str(name), value * scale, float(rest)]


def share(df, group, column):
    g = df.groupby(group)[column].sum()
    return [str(g.idxmax()), float(g.max()), float(g.sum()), float(g.max() / g.sum() * 100)]


def pearson(df, a, b):
    d = df[[a, b]].dropna()
    return [float(stats.pearsonr(d[a], d[b]).statistic), len(d)]


def spearman(df, a, b):
    d = df[[a, b]].dropna()
    return [float(stats.spearmanr(d[a], d[b]).statistic), len(d)]


def two(df, group, column, a, b):
    x, y = df.loc[df[group] == a, column].dropna(), df.loc[df[group] == b, column].dropna()
    return [float(x.mean()), float(y.mean()), float(x.mean() - y.mean()), len(x), len(y)]


def welch(df, group, column, a, b):
    x, y = df.loc[df[group] == a, column].dropna(), df.loc[df[group] == b, column].dropna()
    test = stats.ttest_ind(x, y, equal_var=False)
    ci = test.confidence_interval(0.95)
    pooled = np.sqrt(((len(x) - 1) * x.var() + (len(y) - 1) * y.var()) / (len(x) + len(y) - 2))
    hedges = (x.mean() - y.mean()) / pooled * (1 - 3 / (4 * (len(x) + len(y)) - 9))
    return two(df, group, column, a, b) + [float(ci.low), float(ci.high), float(hedges)]


def months(df, when, column, how="sum"):
    d = df.assign(_m=pd.to_datetime(df[when], format="mixed").dt.to_period("M"))
    return getattr(d.groupby("_m")[column], how)()


def last_two_months(df, when, column, how="sum"):
    """The last month the file covers to its end, against the one before it."""
    s = complete_months(df, when, column, how)
    before, after = float(s.iloc[-2]), float(s.iloc[-1])
    return [before, after, after - before]


def retail(df):
    return df.assign(revenue=df["Quantity"] * df["UnitPrice"])


def prices(df):
    d = df.assign(_d=pd.to_datetime(df["timestamp"], format="mixed")).sort_values(["symbol", "_d"])
    d["ret"] = d.groupby("symbol")["close"].pct_change() * 100
    return d


def total_return(df):
    d = prices(df)
    g = d.groupby("symbol")["close"].agg(["first", "last"])
    r = (g["last"] / g["first"] - 1) * 100
    return [r.idxmax(), float(r.max()), float(r.min()), float(g.loc[r.idxmax(), "first"]), float(g.loc[r.idxmax(), "last"])]


def by_symbol(df, fn):
    d = prices(df)
    return d.groupby("symbol")["ret"].agg(fn)


def drawdown(df):
    d = prices(df)
    d["dd"] = (d["close"] / d.groupby("symbol")["close"].cummax() - 1) * 100
    worst = d.groupby("symbol")["dd"].min()
    name = worst.idxmin()
    mine = d[d["symbol"] == name]
    low_at = mine.loc[mine["dd"].idxmin(), "_d"]
    upto = mine[mine["_d"] <= low_at]
    peak_at = upto.loc[upto["close"].idxmax(), "_d"]
    return [name, float(worst.min()), float(worst.max()), peak_at.strftime("%Y-%m-%d"), low_at.strftime("%Y-%m-%d")]


def variance(df):
    g = df.groupby("department")[["expenses", "budget"]].sum()
    gap = g["expenses"] - g["budget"]
    name = gap.idxmax()
    return [name, float(gap[name]), float(gap[name] / g.loc[name, "budget"] * 100), float(df["expenses"].sum()),
            float(df["budget"].sum()), float(abs(df["expenses"].sum() - df["budget"].sum()))]


def adjusted_difference(df, outcome, group, a, b, control, categorical=False, scale=1.0):
    """Least squares: outcome on (group == a) plus the column held fixed."""
    d = df[df[group].isin([a, b])][[outcome, group, control]].dropna()
    extra = pd.get_dummies(d[control], drop_first=True, dtype=float) if categorical else d[[control]].astype(float)
    x = np.column_stack([np.ones(len(d)), (d[group] == a).astype(float), extra.to_numpy()])
    beta = np.linalg.lstsq(x, d[outcome].to_numpy(float), rcond=None)[0]
    raw = d.loc[d[group] == a, outcome].mean() - d.loc[d[group] == b, outcome].mean()
    return [float(beta[1] * scale), float(raw * scale), len(d)]


def outliers_iqr(s):
    q1, q3 = s.quantile([0.25, 0.75])
    return q1, q3


def complete_months(df, when, column, how="sum"):
    """Month figures without a first or last month the file only partly covers."""
    dates = pd.to_datetime(df[when], format="mixed")
    s = months(df, when, column, how)
    slack = max(dates.drop_duplicates().sort_values().diff().median(), pd.Timedelta(days=1))
    if s.index[-1].end_time.normalize() - dates.max().normalize() > slack:
        s = s.iloc[:-1]
    if dates.min().normalize() - s.index[0].start_time.normalize() > slack:
        s = s.iloc[1:]
    return s


def describe(df, column):
    s = df[column].dropna()
    q1, q3 = outliers_iqr(s)
    return [len(s), float(s.min()), float(s.max()), float(s.mean()), float(s.median()), float(s.std()), float(q1), float(q3)]


def yearly_slope(df):
    y = df.groupby("Year")["Yield"].mean()
    return [float(stats.linregress(y.index, y.values).slope), len(y)]


CHECKS = {
    # travel
    ("airline", "What is the average delay mins?"): lambda d: [d["delay mins"].mean(), len(d)],
    ("airline", "Which route has the highest average delay?"): lambda d: ranked(d, "route", "delay mins"),
    ("airline", "What is the cancellation rate?"): lambda d: [(d["cancelled flights"] > 0).mean() * 100, len(d)],
    ("airline", "Which route has the highest cancellation rate?"):
        lambda d: ranked(d.assign(c=(d["cancelled flights"] > 0).astype(float)), "route", "c", scale=100),
    ("airline", "Which route contributes most to total passengers?"): lambda d: share(d, "route", "pax"),
    ("airline", "Is there a relationship between pax and fuel burn?"): lambda d: pearson(d, "pax", "fuel burn t"),
    ("airline", "Why did pax drop last month?"): lambda d: last_two_months(d, "flight date", "pax"),
    ("airline", "Show passengers by month"): lambda d: [complete_months(d, "flight date", "pax").max(), complete_months(d, "flight date", "pax").min()],
    ("airline", "What is the distribution of delay mins?"): lambda d: describe(d, "delay mins"),
    ("hotel", "Which property has the highest occupancy?"): lambda d: ranked(d, "Property", "Occupancy %"),
    ("hotel", "What is the average ADR by property?"):
        lambda d: [d.groupby("Property")["ADR (EUR)"].mean().min(), d.groupby("Property")["ADR (EUR)"].mean().max(),
                   d["ADR (EUR)"].mean()],
    ("hotel", "Why did occupancy fall last month?"): lambda d: last_two_months(d, "Month", "Occupancy %", "mean")[:2],
    ("hotel", "Which property gets the most complaints?"): lambda d: share(d, "Property", "Guest Complaints"),
    ("hotel", "Is there a relationship between ADR and occupancy?"): lambda d: pearson(d, "ADR (EUR)", "Occupancy %"),
    # education
    ("students", "What is the average final grade G3?"): lambda d: [d["G3"].mean(), len(d)],
    ("students", "Which school performs best on G3?"): lambda d: ranked(d, "school", "G3"),
    ("students", "Do girls and boys differ in G3?"): lambda d: welch(d, "sex", "G3", "F", "M"),
    ("students", "Compare G3 by internet access"): lambda d: welch(d, "internet", "G3", "yes", "no"),
    ("students", "What share of students have G3 below 10?"): lambda d: [(d["G3"] < 10).mean() * 100],
    ("students", "Does studytime affect G3?"): lambda d: pearson(d, "studytime", "G3"),
    ("students", "Is there a relationship between absences and G3?"): lambda d: spearman(d, "absences", "G3"),
    ("students", "How are G3 scores distributed?"): lambda d: describe(d, "G3"),
    ("students", "Which Mjob has the highest average G3?"): lambda d: ranked(d, "Mjob", "G3"),
    ("students", "> and for girls only?"): lambda d: ranked(d[d["sex"] == "F"], "Mjob", "G3"),
    ("students", "Does the sex difference in G3 hold after controlling for studytime?"):
        lambda d: adjusted_difference(d, "G3", "sex", "M", "F", "studytime"),
    # stock market
    ("market", "What is the average closing price by symbol?"):
        lambda d: [d.groupby("symbol")["close"].mean().min(), d.groupby("symbol")["close"].mean().max(), d["close"].mean()],
    ("market", "Which symbol had the highest return?"): total_return,
    ("market", "What is the average daily return of each symbol?"):
        lambda d: [by_symbol(d, "mean").idxmax(), by_symbol(d, "mean").max(), by_symbol(d, "mean").min()],
    ("market", "Which symbol is the most volatile?"):
        lambda d: [by_symbol(d, "std").idxmax(), by_symbol(d, "std").max(), by_symbol(d, "std").min()],
    ("market", "What is the maximum drawdown for each symbol?"): drawdown,
    ("market", "Which symbol has the highest trading volume?"): lambda d: ranked(d, "symbol", "volume"),
    ("market", "Show monthly volume"):
        lambda d: [complete_months(d, "timestamp", "volume").max(), complete_months(d, "timestamp", "volume").min()],
    ("market", "Why did volume increase last month?"): lambda d: last_two_months(d, "timestamp", "volume"),
    ("market", "Is there a relationship between volume and daily return?"):
        lambda d: spearman(prices(d).rename(columns={"ret": "r"}), "r", "volume"),
    # finance
    ("credit", "What is the default rate?"): lambda d: [d["default payment next month"].mean() * 100, len(d)],
    ("credit", "Which education level has the highest default rate?"):
        lambda d: [r for r in ranked(d.assign(c=d["default payment next month"].astype(float)), "EDUCATION", "c", scale=100)],
    ("credit", "Compare default rates by sex"):
        lambda d: [d.loc[d["SEX"] == s, "default payment next month"].mean() * 100 for s in (1, 2)],
    ("credit", "Does credit limit differ between defaulters and non-defaulters?"):
        lambda d: welch(d, "default payment next month", "LIMIT_BAL", 1, 0)[:3],
    ("credit", "Is there a relationship between AGE and LIMIT_BAL?"): lambda d: spearman(d, "AGE", "LIMIT_BAL"),
    ("credit", "Which MARRIAGE group has the most customers?"):
        lambda d: [d["MARRIAGE"].value_counts().idxmax(), d["MARRIAGE"].value_counts().max(), len(d)],
    ("credit", "Does the default rate differ by sex after controlling for education?"):
        lambda d: adjusted_difference(d, "default payment next month", "SEX", 1, 2, "EDUCATION", categorical=True, scale=100),
    ("pnl", "What is the profit margin by department?"):
        lambda d: [(lambda g: g.min() * 100)(d.groupby("department")["profit"].sum() / d.groupby("department")["revenue"].sum()),
                   (lambda g: g.max() * 100)(d.groupby("department")["profit"].sum() / d.groupby("department")["revenue"].sum()),
                   d["profit"].sum() / d["revenue"].sum() * 100],
    ("pnl", "Which department has the largest budget variance?"): variance,
    ("pnl", "Which department contributes most to revenue?"): lambda d: share(d, "department", "revenue"),
    ("pnl", "Why did profit fall last month?"): lambda d: last_two_months(d, "month", "profit"),
    ("pnl", "What is the total cash flow by department?"):
        lambda d: [d.groupby("department")["cash_flow"].sum().min(), d.groupby("department")["cash_flow"].sum().max(),
                   d["cash_flow"].sum()],
    ("pnl", "Is there a relationship between revenue and expenses?"): lambda d: pearson(d, "revenue", "expenses"),
    # business
    ("absence", "What is the average Absenteeism time in hours?"): lambda d: [d["Absenteeism time in hours"].mean()],
    ("absence", "Which Reason for absence has the most hours?"): lambda d: share(d, "Reason for absence", "Absenteeism time in hours"),
    ("absence", "What is the most common Reason for absence?"):
        lambda d: [str(d["Reason for absence"].value_counts().idxmax()), d["Reason for absence"].value_counts().max(),
                   d["Reason for absence"].nunique()],
    ("absence", "Do social smokers have more absence hours?"):
        lambda d: two(d, "Social smoker", "Absenteeism time in hours", 0, 1),
    ("absence", "Is there a relationship between Age and Absenteeism time in hours?"):
        lambda d: spearman(d, "Age", "Absenteeism time in hours"),
    ("absence", "What is the distribution of Body mass index?"): lambda d: describe(d, "Body mass index"),
    ("absence", "Which employees have the most absence hours?"): lambda d: share(d, "ID", "Absenteeism time in hours"),
    ("machines", "What is the machine failure rate?"): lambda d: [d["Machine failure"].mean() * 100],
    ("machines", "Which product Type fails the most?"): lambda d: [top(d, "Type", "Machine failure")[0]],
    ("machines", "Is torque related to rotational speed?"): lambda d: spearman(d, "Torque [Nm]", "Rotational speed [rpm]"),
    ("machines", "Does tool wear differ between failed and healthy machines?"):
        lambda d: welch(d, "Machine failure", "Tool wear [min]", 1, 0),
    # sales
    ("retail", "What is the total revenue?"): lambda d: [retail(d)["revenue"].sum(), len(d)],
    ("retail", "Which Country generates the most revenue?"): lambda d: share(retail(d), "Country", "revenue"),
    ("retail", "Show revenue by month"):
        lambda d: [complete_months(retail(d), "InvoiceDate", "revenue").max(),
                   complete_months(retail(d), "InvoiceDate", "revenue").min()],
    ("retail", "Why did revenue decline last month?"): lambda d: last_two_months(retail(d), "InvoiceDate", "revenue"),
    ("retail", "How many orders are there?"): lambda d: [d["InvoiceNo"].nunique()],
    ("retail", "How many customers are there?"): lambda d: [d["CustomerID"].nunique()],
    ("retail", "Which country has the most orders?"):
        lambda d: [(g := d.groupby("Country")["InvoiceNo"].nunique()).idxmax(), g.max(), g.sum(), g.max() / g.sum() * 100],
    ("retail", "What is the average order value by country?"):
        lambda d: [(a := retail(d).groupby("Country")["revenue"].sum() / d.groupby("Country")["InvoiceNo"].nunique()).min(),
                   a.max(), retail(d)["revenue"].sum() / d["InvoiceNo"].nunique()],
    ("retail", "Compare revenue between United Kingdom and France"):
        lambda d: two(retail(d), "Country", "revenue", "United Kingdom", "France")
        + [retail(d).groupby("Country")["revenue"].sum()[c] for c in ("United Kingdom", "France")],
    ("retail", "What is the distribution of UnitPrice?"): lambda d: describe(d, "UnitPrice"),
    # health
    ("diabetes", "What is the readmission rate?"):
        lambda d: [(v := d["readmitted"].value_counts(normalize=True) * 100)["NO"], v[">30"], v["<30"]],
    ("diabetes", "What is the average time in hospital?"): lambda d: [d["time_in_hospital"].mean(), len(d)],
    ("diabetes", "Which age group has the longest time in hospital?"): lambda d: ranked(d, "age", "time_in_hospital"),
    ("diabetes", "Is there a relationship between num_medications and time_in_hospital?"):
        lambda d: spearman(d, "num_medications", "time_in_hospital"),
    ("diabetes", "Which medical specialty has the most patients?"):
        lambda d: [(g := d[d["medical_specialty"] != "?"].groupby("medical_specialty")["patient_nbr"].nunique()).idxmax(), g.max()],
    ("diabetes", "Compare time in hospital between race groups"):
        lambda d: [(g := d[d["race"] != "?"].groupby("race")["time_in_hospital"].mean()).idxmax(), g.max(), g.idxmin(), g.min()],
    ("diabetes", "What is the distribution of num_lab_procedures?"): lambda d: describe(d, "num_lab_procedures"),
    # agriculture
    ("crops", "What is the average Yield by Crop?"):
        lambda d: [d.groupby("Crop")["Yield"].mean().min(), d.groupby("Crop")["Yield"].mean().max(), d["Yield"].mean()],
    ("crops", "Which State has the highest yield?"): lambda d: ranked(d, "State", "Yield"),
    ("crops", "Does rainfall affect yield?"): lambda d: spearman(d, "Annual_Rainfall", "Yield"),
    ("crops", "Which crop has the largest total production?"): lambda d: share(d, "Crop", "Production"),
    ("crops", "How has yield changed over the years?"): yearly_slope,
    ("crops", "Compare yield between Kharif and Rabi"): lambda d: welch(d, "Season", "Yield", "Kharif", "Rabi"),
    ("crops", "Why did production fall between 2018 and 2019?"): lambda d: two(d, "Year", "Production", 2018, 2019)[:3],
    # unknown
    ("custom", "Which kind has the highest score_x?"): lambda d: ranked(d, "kind", "score_x"),
    ("custom", "Compare score_x by zone"): lambda d: welch(d, "zone", "score_x", "outer", "inner")[:3],
    ("custom", "What is the average flux?"): lambda d: [d["flux"].mean(), len(d)],
    ("custom", "Is there a relationship between flux and score_x?"): lambda d: spearman(d, "flux", "score_x"),
}


def main(argv: list[str]) -> int:
    results = json.loads(open(argv[0]).read())
    frames: dict[str, pd.DataFrame] = {}
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])   # answers passed, answers checked, figures compared
    failures, seen = [], set()
    for r in results:
        key = (r["dataset"], r["question"])
        if key not in CHECKS or key in seen:
            continue
        seen.add(key)
        if r["dataset"] not in frames:
            frames[r["dataset"]] = pd.read_csv(r["path"], low_memory=False)
        report = r.get("report") or {}
        summary = report.get("summary")                       # a two-period investigation states its answer here
        headline = str(report.get("headline") or (summary if isinstance(summary, str) else "") or "")
        entry = counts[r["domain"]]
        entry[1] += 1
        if r["status"] != "done" or not headline:
            failures.append(f"{key}: no answer ({r['status']})")
            continue
        expected = CHECKS[key](frames[r["dataset"]])
        missing = []
        for value in expected:
            entry[2] += 1
            if isinstance(value, str):
                if value not in headline:
                    missing.append(value)
            elif not shown(headline, float(value)):
                missing.append(round(float(value), 4))
        if missing:
            failures.append(f"{key}: not in the headline: {missing}\n      headline: {headline[:420]}")
        else:
            entry[0] += 1
    for line in failures:
        print("MISMATCH", line)
    asked = {r["dataset"] for r in results}
    unrun = [k for k in CHECKS if k[0] in asked and k not in seen]
    for k in unrun:
        print("NOT ASKED", k)
    for domain, (ok, total, figures) in counts.items():
        print(f"{domain}: {ok}/{total} answers agree ({figures} figures and names compared)")
    print(f"total: {sum(c[0] for c in counts.values())}/{sum(c[1] for c in counts.values())} answers, "
          f"{sum(c[2] for c in counts.values())} figures and names")
    return 0 if not failures and not unrun else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
