"""A metric over the dataset's own calendar: trend, rolling average, shifts, spikes and seasonality.

Only a real date column is ever used. Comparing two periods and decomposing the change is app.investigator's job."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app import config, metric_engine as me
from app.analyst.forecasting import FREQ_NAMES, infer_grain
from app.inquiry.study import Study, num, say
from app.stats import methods as m
from app.stats import selector, series as ts
from app.stats.result import BIAS_NOTE, OBSERVATIONAL_NOTE, build, p_text, unavailable

MAX_POINTS = 400
ORDER = ["D", "W", "M", "Q", "Y"]
WINDOW = {"D": 7, "W": 4, "M": 3, "Q": 4, "Y": 3}


def period_label(p, freq: str) -> str:
    return f"week of {p.start_time.date()}" if freq == "W" else str(p)


def _resolution(dates: pd.Series) -> str:
    """The finest calendar period the dates themselves distinguish, whatever the number of records for each entity."""
    days = pd.Series(dates.dt.normalize().unique())
    for freq, coarser in (("D", "W"), ("W", "M"), ("M", "Q"), ("Q", "Y")):
        if len(days) > 1.5 * days.dt.to_period(coarser).nunique():
            return freq
    return "Y"


def metric_series(study: Study) -> tuple[pd.Series, str, str]:
    """(value per period, grain, how it was computed)."""
    plan, target = study.plan, study.plan.target
    time_column = plan.time_column
    if study.catalog.col(time_column).kind == "year":        # a column of years: each is the first day of that year
        years = pd.to_numeric(study.df[time_column], errors="coerce")
        dates = pd.to_datetime(years.dropna().astype(int).astype(str), format="%Y").reindex(study.df.index)
    else:
        dates = pd.to_datetime(study.df[time_column], errors="coerce")
    valid = dates.notna()
    bad = int((~valid).sum())
    if bad:
        study.limit(f"{say(bad)} row(s) with no readable date in '{time_column}' are left out of the time analysis.")
    if valid.sum() < 2 or dates[valid].nunique() < 2:
        raise ValueError(f"'{time_column}' has fewer than two distinct dates")
    frame = study.df[valid].copy()
    dates = dates[valid]
    entity = next(iter(study.catalog.identifiers), None)
    grain = infer_grain(frame.assign(**{time_column: dates}), time_column, entity)
    span = (dates.max() - dates.min()).days
    freq = grain["freq"] or "D"
    asked = plan.grain
    finest = _resolution(dates)
    if asked and ORDER.index(asked) < ORDER.index(finest):
        study.limit(f"The dates are no finer than one per {FREQ_NAMES[finest]}, so figures per {FREQ_NAMES[asked]} cannot be "
                    f"given; they are per {FREQ_NAMES[finest]}.")
        asked, freq = None, finest
    # fine enough to show movement, coarse enough that each period holds real data
    if asked:
        freq = asked
    elif freq == "D" and span > MAX_POINTS:
        freq = "W" if span / 7 <= 160 else "M"
    elif freq == "D" and span >= 540:
        freq = "M"
    elif freq == "D" and span >= 120:
        freq = "W"
    if plan.intent == "seasonality" and not asked:       # months show the year's cycle; days show the week's
        if span >= 760:
            freq = "M"
        elif finest == "D" and span >= 56:
            freq = "D"
    periods = dates.dt.to_period(freq)
    full = pd.period_range(periods.min(), periods.max(), freq=freq)
    if len(full) > MAX_POINTS:
        if asked:
            study.limit(f"{say(len(full))} {FREQ_NAMES[freq]}s are more than can be shown, so a longer period is used.")
        freq = ORDER[min(ORDER.index(freq) + 1, len(ORDER) - 1)]
        periods = dates.dt.to_period(freq)
        full = pd.period_range(periods.min(), periods.max(), freq=freq)
    if target["kind"] == "ratio":
        values = {}
        for p, part in frame.groupby(periods):
            top, bottom = me.evaluate(part, target["numerator"])["value"], me.evaluate(part, target["denominator"])["value"]
            values[p] = top / bottom if top is not None and bottom else np.nan
        s = pd.Series(values, dtype=float).reindex(full)
        how = f"{target['numerator']} / {target['denominator']} per {FREQ_NAMES[freq]}"
    else:
        v = study.values(target, frame)
        total = target["kind"] == "column" and target.get("additive") and plan.aggregation != "mean"
        grouped = v.groupby(periods)
        s = (grouped.sum(min_count=1) if total else grouped.mean()).reindex(full)
        if total:
            empty = int(s.isna().sum())
            s = s.fillna(0.0)
            if empty:
                study.assume(f"{say(empty)} {FREQ_NAMES[freq]}(s) with no records count as zero, because the metric is a total.")
        how = f"{'total' if total else 'average'} {target['label']} per {FREQ_NAMES[freq]}"
    # a first or last period the data only partly covers is not comparable with full ones
    partial: list = []
    whole = s
    if (len(s) > 3 or plan.listing) and freq != "D":
        step = float(grain.get("step_days") or 1)
        if (full[-1].end_time.normalize() - dates.max().normalize()).days > max(1.0, step):
            partial.append(full[-1])
            s = s.iloc[:-1]
        if (dates.min().normalize() - full[0].start_time.normalize()).days > max(1.0, step):
            partial.append(full[0])
            s = s.iloc[1:]
    if partial and not len(s):                    # nothing but incomplete periods: show them, and say what they are
        s, partial = whole, []
        study.limit(f"Every {FREQ_NAMES[freq]} here is incomplete: the data covers only part of each, so they are not "
                    "comparable with one another.")
        s.attrs["all_incomplete"] = True
    if partial:
        study.limit(f"Incomplete period(s) {', '.join(period_label(p, freq) for p in sorted(partial))} are left out: the data "
                    "covers only part of them.")
    s.attrs["incomplete"] = [(period_label(p, freq), num(whole[p], 10)) for p in sorted(partial)]
    study.empty_periods = {period_label(p, freq) for p in full.difference(periods.dropna().unique())}
    return s, freq, how


def _periods(study: Study, labels: list, values: list, incomplete: list, scale: int, how: str, bucket: str, what: str,
             kind: str = "complete ") -> str:
    """The figure for every period, as asked: a table that marks the incomplete ones, and the sentence that sums it up."""
    hi, lo = int(np.argmax(values)), int(np.argmin(values))
    rows = [[lab, v] for lab, v in zip(labels, values)] + [[f"{lab} (incomplete)", None if v is None else v * scale]
                                                           for lab, v in incomplete]
    rows.sort(key=lambda r: r[0])
    study.record("periods", f"Every {bucket}", f"The figure asked for in each {bucket}, incomplete ones marked",
                 {"periods": [r[0] for r in rows], "values": [r[1] for r in rows], "complete_periods": len(values),
                  "highest": values[hi], "lowest": values[lo], "latest": values[-1]}, method=how)
    study.table(f"{what.capitalize()} by {bucket}", [bucket, what], rows[-30:],
                "An incomplete period holds only part of its days, so it is not comparable with the others.")
    unrecorded = " (no records, counted as zero)" if labels[lo] in getattr(study, "empty_periods", ()) else ""
    return (f"{how.capitalize()} over {say(len(values))} {kind or 'incomplete '}{bucket}s, {labels[0]} to {labels[-1]}: highest "
            f"{say(num(values[hi], 2))} in {labels[hi]}, lowest {say(num(values[lo], 2))} in {labels[lo]}{unrecorded}, latest "
            f"{say(num(values[-1], 2))} in {labels[-1]}.")


def _listing(study: Study, labels: list, values: list, incomplete: list, scale: int, how: str, bucket: str, what: str,
             clean: pd.Series, kind: str) -> None:
    """The report for a listing too short to look for movement in."""
    study.headline = _periods(study, labels, values, incomplete, scale, how, bucket, what, kind)
    study.finding(f"{what.capitalize()} by {bucket}", study.headline, "descriptive", importance=3.0)
    study.verdict = ("descriptive", f"Figures by {bucket}")
    study.kpi(f"Latest {bucket}: {what}", float(values[-1]), _period_check(study, clean.index[-1:], len(values)))
    study.kpi(f"Average per {bucket}", float(np.mean(values)), _period_check(study, clean.index, len(values), average=True))
    study.charts.insert(0, {"title": how.capitalize(), "plotly_json": {
        "data": [{"type": "bar", "name": what, "x": labels, "y": [num(v, 4) for v in values]}],
        "layout": {"title": {"text": how.capitalize()}, "xaxis": {"type": "category", "automargin": True},
                   "yaxis": {"title": {"text": what}}}}})
    study.record("average", f"Average per {bucket}", "The average of the complete periods", {"average": float(np.mean(values))})


def _period_check(study: Study, periods, count: int, average: bool = False) -> dict | None:
    """How a figure of the series is computed a second time from the file: the rows dated in those periods, added up (and
    divided by the number of periods for an average per period). None where that is not what the figure is."""
    plan, target = study.plan, study.plan.target
    if target["kind"] not in ("column", "composite", "rate"):
        return None
    total = target["kind"] == "column" and target.get("additive") and plan.aggregation != "mean"
    if not total and (average or plan.aggregation not in (None, "mean")):
        return None                       # an average of period averages is not the average of the rows
    stretch = list(periods)
    if average and any(b != a + 1 for a, b in zip(stretch, stretch[1:])):
        return None
    stamp = "%Y-%m-%d %H:%M:%S"
    return {"type": "period", "agg": "sum" if total else "mean", "columns": target["columns"], "level": target.get("level"),
            "percent": target["kind"] == "rate", "time_column": plan.time_column,
            "per": count if average else 1, "start": stretch[0].start_time.strftime(stamp),
            "end": (stretch[-1] + 1).start_time.strftime(stamp)}


def _trend_stat(y: np.ndarray, what: str, bucket: str) -> dict:
    alpha, level = config.HYP_SIGNIFICANCE_ALPHA, config.STAT_CONFIDENCE_LEVEL
    common = dict(method="trend_newey_west", method_label="linear trend with Newey-West standard errors", design="time_series",
                  estimand=f"trend in {what} per {bucket}", alpha=alpha, sample={"n": len(y), "bucket": bucket},
                  limitations=selector.SERIES_LIMITS + ["A straight line is a simplification of how the series moves.",
                                                        OBSERVATIONAL_NOTE, BIAS_NOTE])
    if len(y) < config.STAT_MIN_SERIES_POINTS:
        return unavailable(reason=f"{len(y)} {bucket} values: at least {config.STAT_MIN_SERIES_POINTS} are needed", **common)
    if y.std() == 0:
        return unavailable(reason="the series is constant", **common)
    fit = ts.linear_trend(y, level)
    if fit["p_value"] is None:
        return unavailable(reason="the trend's uncertainty could not be estimated", **common)
    return build(status="ok", selection=["the question is how the metric moves across consecutive periods",
                                         "standard errors allow for autocorrelation (Newey-West)"],
                 estimate=fit["estimate"],
                 interval={"low": fit["low"], "high": fit["high"], "level": level, "method": "t interval, Newey-West"},
                 test={"name": "t-test of the trend slope (Newey-West)", "statistic_name": "t", "statistic": fit["statistic"],
                       "df": float(fit["df"]), "p_value": fit["p_value"], "null": f"{what} has no trend",
                       "alternative": "it is rising or falling"},
                 significant=fit["p_value"] < alpha, details={"intercept": fit["intercept"], "lags": fit["lags"]}, **common)


def _spikes(s: pd.Series, freq: str) -> list[tuple]:
    """Periods far from the typical level around them (robust score of the gap to a centred rolling median)."""
    if len(s.dropna()) < 8:
        return []
    window = max(5, WINDOW[freq] * 2 + 1)
    base = s.rolling(window, center=True, min_periods=3).median()
    gap = (s - base).dropna()
    mad = float((gap - gap.median()).abs().median())
    if mad <= 0:
        mad = float(gap.abs().mean()) / 1.2533 if gap.abs().mean() > 0 else 0
    if mad <= 0:
        return []
    score = 0.6745 * (gap - gap.median()) / mad
    hits = score[score.abs() > 3.5]
    return [(period_label(p, freq), float(s[p]), float(base[p]), float(score[p])) for p in hits.abs().sort_values(ascending=False).index[:8]]


def _season(s: pd.Series, freq: str) -> dict | None:
    """Whether values differ by position in the calendar once a straight-line trend is removed."""
    clean = s.dropna()
    if freq == "D" and len(clean) >= 28:
        key, name = clean.index.dayofweek, "day of the week"
        names = {i: d for i, d in enumerate(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])}
        cycles = len(clean) / 7
    elif freq == "M" and len(clean) >= 24:
        key, name = clean.index.month, "month of the year"
        names = {i: pd.Timestamp(2000, i, 1).strftime("%B") for i in range(1, 13)}
        cycles = len(clean) / 12
    elif freq == "Q" and len(clean) >= 8:
        key, name = clean.index.quarter, "quarter of the year"
        names = {i: f"Q{i}" for i in range(1, 5)}
        cycles = len(clean) / 4
    elif freq == "W" and len(clean) >= 104:
        key, name = clean.index.start_time.month, "month of the year"
        names = {i: pd.Timestamp(2000, i, 1).strftime("%B") for i in range(1, 13)}
        cycles = len(clean) / 52
    else:
        return None
    t = np.arange(len(clean))
    slope, intercept = np.polyfit(t, clean.to_numpy(float), 1)
    detrended = clean.to_numpy(float) - (intercept + slope * t)
    groups: dict = {}
    for k, v, raw in zip(key, detrended, clean.to_numpy(float)):
        groups.setdefault(int(k), []).append((v, raw))
    usable = {k: v for k, v in groups.items() if len(v) >= 2}
    if len(usable) < 2:
        return None
    arrays = [np.array([a for a, _ in v]) for v in usable.values()]
    if np.concatenate(arrays).std() == 0:
        return None
    test = m.kruskal(arrays)
    share = m.eta_squared(arrays)
    means = [(names[k], float(np.mean([r for _, r in v])), float(np.mean([a for a, _ in v])), len(v)) for k, v in sorted(usable.items())]
    return {"cycle": name, "cycles": float(cycles), "p": test["p_value"], "share": share, "rows": means}


def series_analysis(study: Study) -> None:
    plan, target = study.plan, study.plan.target
    try:
        s, freq, how = metric_series(study)
    except ValueError as e:
        study.headline = f"No time analysis is possible: {e}."
        study.verdict = ("inconclusive", "Not enough dated records")
        study.limit(str(e).capitalize() + ".")
        study.record("series", "Dates", "Why no series could be built", {"rows": int(len(study.df))}, status="unavailable")
        return
    bucket = FREQ_NAMES[freq]
    incomplete = s.attrs.get("incomplete") or []
    kind = "" if s.attrs.get("all_incomplete") else "complete "
    clean = s.dropna()
    scale = 100 if target["kind"] == "rate" or target.get("percent") else 1
    clean = clean * scale
    labels = [period_label(p, freq) for p in clean.index]
    y = clean.to_numpy(float)
    what = target["label"]
    if len(y) < 3 and plan.listing and len(y):
        _listing(study, labels, y.tolist(), incomplete, scale, how, bucket, what, clean, kind)
        study.limit(f"Only {say(len(y))} {kind}{bucket}(s) of data: too few to say whether there is a trend.")
        return
    if len(y) < 3:
        study.headline = f"Only {say(len(y))} complete {bucket}(s) of data: too few to describe movement over time."
        study.verdict = ("inconclusive", "Series too short")
        study.limit("A trend needs more periods than the data holds.")
        study.record("series", how, "The series", {"periods": labels, "values": y.tolist(), "count": len(y)})
        return
    window = min(WINDOW[freq], max(2, len(y) // 3))
    rolling = clean.rolling(window, min_periods=window).mean()
    third = max(1, len(y) // 4)
    early, late = float(y[:third].mean()), float(y[-third:].mean())
    change = late - early
    change_pct = change / abs(early) * 100 if early else None
    hi, lo = int(np.argmax(y)), int(np.argmin(y))
    facts = {"periods": labels, "values": [float(v) for v in y], "count": len(y), "first": float(y[0]), "last": float(y[-1]),
             "early_average": early, "late_average": late, "periods_averaged": third, "change": change,
             "change_percent": change_pct, "highest": float(y[hi]), "lowest": float(y[lo]), "rolling_window": window,
             "average": float(y.mean())}
    study.record("series", how.capitalize(), "The metric in every period", facts, method=how)
    study.table(f"{how.capitalize()}", [bucket, what, f"{window}-{bucket} average"],
                [[lab, v, None if pd.isna(r) else r] for lab, v, r in list(zip(labels, y, rolling))[-30:]],
                "The most recent periods." if len(y) > 30 else "")
    study.kpi(f"Latest {bucket}: {what}", float(y[-1]), _period_check(study, clean.index[-1:], len(y)))
    study.kpi(f"Average per {bucket}", float(y.mean()), _period_check(study, clean.index, len(y), average=True))
    listed = _periods(study, labels, y.tolist(), incomplete, scale, how, bucket, what, kind) if plan.listing else ""
    chart = [{"type": "scatter", "mode": "lines+markers", "name": what, "x": labels, "y": [num(v, 4) for v in y]},
             {"type": "scatter", "mode": "lines", "name": f"{window}-{bucket} average", "x": labels,
              "y": [None if pd.isna(v) else num(v, 4) for v in rolling]}]

    trend = study.test(_trend_stat(y, what, bucket), f"Trend in {what}", "Whether there is a steady rise or fall",
                       "primary" if plan.intent == "trend" else "supporting")
    if trend["status"] == "ok":
        slope = trend["estimate"]
        study.record("trend", f"Size of the trend in {what}", "How much it moves per period",
                     {"slope": slope, "change_per_period": abs(slope)}, method="least squares")
        direction = "rising" if slope > 0 else "falling"
        if trend["significant"]:
            text = (f"{what.capitalize()} is {direction} by about {say(num(abs(slope), 3))} per {bucket} (95% interval "
                    f"{say(num(trend['interval']['low'], 3))} to {say(num(trend['interval']['high'], 3))}, "
                    f"{p_text(trend['test']['p_value'])}) over {say(len(y))} {bucket}s.")
            t_verdict, status = "supported", "Supported"
            intercept = trend["details"]["intercept"]
            chart.append({"type": "scatter", "mode": "lines", "name": "trend line", "x": [labels[0], labels[-1]],
                          "y": [num(intercept, 4), num(intercept + slope * (len(y) - 1), 4)], "line": {"dash": "dash"}})
        else:
            text = (f"No steady trend is clear over {say(len(y))} {bucket}s (slope {say(num(slope, 3))} per {bucket}, "
                    f"{p_text(trend['test']['p_value'])}).")
            t_verdict, status = "not_supported", "Inconclusive"
        study.hypothesis(f"{what.capitalize()} has a steady trend", status, [text], effect=say(num(slope, 3)) + f" per {bucket}")
    else:
        text, t_verdict = f"A trend could not be tested: {trend['reason']}.", "inconclusive"
        study.limit(text)
    study.finding("Trend", text, t_verdict, importance=3.0 if plan.intent == "trend" else 2.0)
    study.finding("Start against end",
                  f"The first {say(third)} {bucket}(s) averaged {say(num(early, 2))} and the last {say(third)} averaged "
                  f"{say(num(late, 2))}" + (f", a change of {say(num(change_pct, 1))}%." if change_pct is not None else "."),
                  "descriptive", importance=2.2)
    study.finding("Highest and lowest", f"Highest: {say(num(y[hi], 2))} in {labels[hi]}. Lowest: {say(num(y[lo], 2))} in "
                  f"{labels[lo]}.", "descriptive", importance=1.2)
    if len(y) >= 2 * config.STAT_MIN_SERIES_POINTS:
        half = len(y) // 2
        a = float(np.polyfit(np.arange(half), y[:half], 1)[0])
        b = float(np.polyfit(np.arange(len(y) - half), y[half:], 1)[0])
        study.record("reversal", "Direction in each half", "Whether the direction changed", {"first_half_slope": a, "second_half_slope": b,
                      "first_half_change_per_period": abs(a), "second_half_change_per_period": abs(b)},
                     method="least squares on each half")
        if a * b < 0:
            study.finding("The direction changed",
                          f"The first half {'rose' if a > 0 else 'fell'} by about {say(num(abs(a), 3))} per {bucket}; the second "
                          f"half {'rose' if b > 0 else 'fell'} by about {say(num(abs(b), 3))}. This is a description of each "
                          "half, not a tested reversal.", "descriptive", importance=2.4 if plan.intent == "trend" else 1.6)

    shift = selector.change_point(y, labels, what=what, bucket=bucket)
    shift = study.test(shift, f"A shift in the level of {what}", "Whether the level jumped at some point",
                       "primary" if plan.intent == "change_point" else "supporting")
    shift_text = ""
    if shift["status"] == "ok":
        d = shift["details"]
        if shift["significant"]:
            shift_text = (f"The level shifted after {d['shift_after']}: it averaged {say(num(d['mean_before'], 2))} before and "
                          f"{say(num(d['mean_after'], 2))} from {d['first_bucket_after_shift']} on "
                          f"({p_text(shift['test']['p_value'])}, approximate).")
            study.finding("A change in level", shift_text, "supported", importance=3.2 if plan.intent == "change_point" else 2.5)
        else:
            shift_text = f"No single shift in level is clear ({p_text(shift['test']['p_value'])})."
            study.finding("No clear change point", shift_text, "not_supported",
                          importance=3.0 if plan.intent == "change_point" else 0.8)
        if trend["status"] == "ok" and trend["significant"] and shift["significant"]:
            study.limit("A steady trend also looks like a shift to a change-point test; with both present, the data cannot say "
                        "which describes it better.")
    elif plan.intent == "change_point":
        shift_text = f"A change point could not be tested: {shift['reason']}."
        study.limit(shift_text)

    spikes = _spikes(clean, freq)
    if spikes:
        study.table(f"Unusual {bucket}s", [bucket, what, "typical level around it", "robust score"],
                    [[p, v, b, z] for p, v, b, z in spikes], "A robust score beyond 3.5 either way.")
        study.record("spikes", f"Unusual {bucket}s", "How many stand out", {"count": len(spikes), "largest_value": spikes[0][1],
                     "largest_typical": spikes[0][2]}, method="rolling median, robust score")
        p, v, b, z = spikes[0]
        study.finding(f"{say(len(spikes))} unusual {bucket}(s)",
                      f"The largest is a {'spike' if v > b else 'drop'} in {p}: {say(num(v, 2))} against a typical "
                      f"{say(num(b, 2))} around it.", "supported", importance=2.3)

    season = _season(clean, freq)
    season_text = ""
    if season:
        study.table(f"By {season['cycle']}", [season["cycle"], f"average {what}", "average gap from trend", "periods"],
                    [list(r) for r in season["rows"]])
        top = max(season["rows"], key=lambda r: r[2])
        bottom = min(season["rows"], key=lambda r: r[2])
        study.record("seasonality", f"By {season['cycle']}", "Whether the calendar position matters",
                     {"cycles": season["cycles"], "p": season["p"], "share_percent": (season["share"] or 0) * 100,
                      "highest": top[1], "lowest": bottom[1]}, method="Kruskal-Wallis on values with the trend removed")
        if season["p"] < config.HYP_SIGNIFICANCE_ALPHA:
            season_text = (f"There is a pattern by {season['cycle']}: {top[0]} runs highest (average {say(num(top[1], 2))}) and "
                           f"{bottom[0]} lowest ({say(num(bottom[1], 2))}), {p_text(season['p'])}.")
            if bottom[1] == 0 and getattr(study, "empty_periods", None):
                season_text += (f" {bottom[0]} shows zero because it has no records, which are counted as zero in a total; "
                                "check whether nothing happened or nothing was recorded.")
            status, verdict = "Supported", "supported"
        else:
            season_text = f"No clear pattern by {season['cycle']} ({p_text(season['p'])})."
            status, verdict = "Inconclusive", "not_supported"
        study.finding("Seasonality", season_text, verdict, importance=3.3 if plan.intent == "seasonality" else 1.4)
        study.hypothesis(f"{what.capitalize()} repeats with the {season['cycle']}", status, [season_text])
        if season["cycles"] < 3:
            study.limit(f"Only about {say(num(season['cycles'], 1))} full cycles are available, so a seasonal pattern is weakly "
                        "supported at best.")
    elif plan.intent == "seasonality":
        study.record("season_needs", "What seasonality needs", "Why it could not be tested",
                     {"full_cycles_needed": 2, "monthly_values_needed": 24, "periods": len(y)})
        season_text = ("Seasonality cannot be assessed: at least two full cycles of data are needed (for months, 24 monthly "
                       "values).")
        study.finding("Seasonality not testable", season_text, "inconclusive", importance=3.3)
        study.limit(season_text)
        study.hypothesis(f"{what.capitalize()} is seasonal", "Not testable", [season_text])

    study.charts.insert(0, {"title": how.capitalize(), "plotly_json": {
        "data": chart, "layout": {"title": {"text": how.capitalize()}, "xaxis": {"type": "category", "automargin": True},
                                  "yaxis": {"title": {"text": what}}}}})
    if plan.intent == "seasonality":
        study.headline = season_text
        study.verdict = ("supported" if "There is a pattern" in season_text else "inconclusive" if "cannot" in season_text
                         else "not_supported", "Seasonality")
    elif plan.intent == "change_point":
        study.headline = shift_text or text
        study.verdict = ("supported" if shift["status"] == "ok" and shift.get("significant") else
                         "inconclusive" if shift["status"] != "ok" else "not_supported", "Change in level")
    elif listed:
        study.headline = listed
        study.verdict = ("descriptive", f"Figures by {bucket}")
    else:
        study.headline = text
        study.verdict = (t_verdict, "Trend over time")
    study.limit("A movement over time shows when something changed, not why.")
    study.suggest(f"Why did {what} change last month?", f"Is {what} seasonal?", f"When did {what} shift?")
