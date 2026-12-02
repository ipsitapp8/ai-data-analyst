"""Does a term add anything to a linear model that already holds other columns fixed?

Used for questions the two-sample methods cannot answer: whether one column is still associated with an outcome
once others are accounted for, and whether the association of one column depends on the level of another
(an interaction). Both are the F test of two nested least-squares models on the same complete rows."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from app import config
from app.stats import series as ts
from app.stats.result import BIAS_NOTE, OBSERVATIONAL_NOTE, build, unavailable

MODEL_LIMITS = [
    "This is an adjusted association, not a causal estimate: it holds fixed only the listed columns, and anything the "
    "dataset does not record is not accounted for.",
    "The F test assumes the scatter around the model is of similar size in every group; unequal spread can make its "
    "p-value too small or too large.",
    OBSERVATIONAL_NOTE, BIAS_NOTE]


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def complete_frame(y, columns: dict) -> tuple[pd.DataFrame, list[str], list[dict], int]:
    """(complete rows, usable column names, columns dropped with the reason, rows left out). The outcome is '__y'."""
    frame = pd.DataFrame({"__y": pd.to_numeric(pd.Series(y).reset_index(drop=True), errors="coerce")})
    for name, values in columns.items():
        s = pd.Series(values).reset_index(drop=True)
        frame[name] = pd.to_numeric(s, errors="coerce") if _is_numeric(s) else s.astype("object")
    total = len(frame)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    usable, dropped = [], []
    for name in columns:
        levels = frame[name].nunique()
        if levels < 2:
            dropped.append({"column": name, "reason": "it has a single value in the rows analysed"})
        elif not _is_numeric(frame[name]) and levels > config.STAT_MAX_CONTROL_LEVELS:
            dropped.append({"column": name, "reason": f"{levels} distinct values (more than {config.STAT_MAX_CONTROL_LEVELS})"})
        else:
            usable.append(name)
    return frame, usable, dropped, total - len(frame)


def design_block(frame: pd.DataFrame, name: str) -> tuple[list[np.ndarray], list[str]]:
    """Model columns for one dataset column: itself if numeric, else one indicator per level but the most frequent."""
    s = frame[name]
    if _is_numeric(s):
        return [s.to_numpy(float)], [name]
    text = s.astype(str)
    levels = text.value_counts().index[1:]
    return [(text == lvl).to_numpy(float) for lvl in levels], [f"{name} = {lvl}" for lvl in levels]


def matrix(frame: pd.DataFrame, names: list[str]) -> tuple[np.ndarray, list[str]]:
    cols, labels = [np.ones(len(frame))], ["(intercept)"]
    for n in names:
        c, lab = design_block(frame, n)
        cols += c
        labels += lab
    return np.column_stack(cols), labels


def _sse(X: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Residual sum of squares and rank; a rank-revealing solve, so redundant columns cost no degrees of freedom."""
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    return float(e @ e), int(rank)


def r_squared(frame: pd.DataFrame, names: list[str]) -> dict | None:
    y = frame["__y"].to_numpy(float)
    sst = float(((y - y.mean()) ** 2).sum())
    if sst <= 0:
        return None
    X, _ = matrix(frame, names)
    sse, rank = _sse(X, y)
    n = len(y)
    r2 = max(0.0, 1 - sse / sst)
    adjusted = None if n <= rank else 1 - (1 - r2) * (n - 1) / (n - rank)
    return {"r_squared": r2, "adjusted_r_squared": adjusted, "n": n, "parameters": rank, "sse": sse, "sst": sst}


def _nested(y: np.ndarray, reduced: np.ndarray, full: np.ndarray) -> dict | None:
    sse_r, rank_r = _sse(reduced, y)
    sse_f, rank_f = _sse(full, y)
    q, df = rank_f - rank_r, len(y) - rank_f
    sst = float(((y - y.mean()) ** 2).sum())
    if q <= 0 or df <= 0 or sst <= 0 or sse_f <= 1e-12 * sst:
        return None
    gain = max(0.0, sse_r - sse_f)
    f = (gain / q) / (sse_f / df)
    return {"f": float(f), "q": q, "df": df, "p": float(st.f.sf(f, q, df)), "delta_r2": gain / sst,
            "partial_eta2": gain / sse_r if sse_r > 0 else None, "r2_full": 1 - sse_f / sst, "r2_reduced": 1 - sse_r / sst}


def _result(fit: dict, *, estimand: str, null: str, alpha: float, common: dict, selection: list[str], details: dict) -> dict:
    return build(status="ok", method="nested_f", method_label="F test of nested least-squares models", design="regression",
                 estimand=estimand, alpha=alpha, selection=selection, estimate=fit["delta_r2"],
                 test={"name": "F test of the added term(s)", "statistic_name": "F", "statistic": fit["f"],
                       "df": [float(fit["q"]), float(fit["df"])], "p_value": fit["p"], "null": null,
                       "alternative": "it adds something"},
                 effects=[{"name": "added share of variance (change in R squared)", "value": fit["delta_r2"]},
                          {"name": "partial eta squared", "value": fit["partial_eta2"]}],
                 significant=fit["p"] < alpha, details={**details, "r_squared_with": fit["r2_full"],
                                                        "r_squared_without": fit["r2_reduced"]}, **common)


def partial_correlation(y, x, controls: dict) -> dict | None:
    """The correlation of what is left of two numbers once the control columns are taken out of both (least squares),
    on the rows complete in every column used; None when nothing is left to correlate."""
    frame, usable, _, _ = complete_frame(y, {"__x": pd.to_numeric(pd.Series(x), errors="coerce"), **controls})
    held = [c for c in usable if c != "__x"]
    if "__x" not in usable or not held:
        return None
    X, _ = matrix(frame, held)
    if len(frame) < config.STAT_ROWS_PER_COEFFICIENT * (X.shape[1] + 1):
        return None
    left = []
    for column in ("__y", "__x"):
        values = frame[column].to_numpy(float)
        residual = values - X @ np.linalg.lstsq(X, values, rcond=None)[0]
        if float(residual @ residual) <= 1e-12 * float(((values - values.mean()) ** 2).sum()):
            return None          # the controls determine this column completely
        left.append(residual)
    return {"r": float(np.corrcoef(*left)[0, 1]), "n": int(len(frame)), "controls": held}


def added_term(y, term_name: str, term, controls: dict, *, what: str, alpha: float | None = None) -> dict:
    """Whether `term` is associated with the outcome once `controls` are held fixed."""
    alpha = config.HYP_SIGNIFICANCE_ALPHA if alpha is None else alpha
    frame, usable, dropped, excluded = complete_frame(y, {term_name: term, **controls})
    held = [c for c in usable if c != term_name]
    estimand = f"share of the variation in {what} explained by {term_name} beyond {', '.join(held) or 'nothing'}"
    common = dict(sample={"n": int(len(frame)), "excluded": {"rows_with_missing_values": excluded, "columns_dropped": dropped},
                          "exclusion_rule": "rows missing the outcome or any used column are left out"},
                  limitations=list(MODEL_LIMITS))
    fail = dict(method="nested_f", method_label="F test of nested least-squares models", design="regression",
                estimand=estimand, alpha=alpha)
    if term_name not in usable:
        return unavailable(reason=f"{term_name} does not vary in the rows analysed", **fail, **common)
    full, _ = matrix(frame, held + [term_name])
    need = config.STAT_ROWS_PER_COEFFICIENT * full.shape[1]
    if len(frame) < need:
        return unavailable(reason=f"{len(frame)} complete rows for {full.shape[1]} coefficients: at least {need} are needed",
                           **fail, **common)
    reduced, _ = matrix(frame, held)
    fit = _nested(frame["__y"].to_numpy(float), reduced, full)
    if fit is None:
        return unavailable(reason=f"{term_name} is fully determined by the columns held fixed, or the model fits exactly",
                           **fail, **common)
    details = {"controls": held, "term": term_name}
    if _is_numeric(frame[term_name]):
        try:
            c = ts.coefficient(ts.ols(full, frame["__y"].to_numpy(float), cov="HC3"), full.shape[1] - 1,
                               config.STAT_CONFIDENCE_LEVEL)
            details["slope"] = {k: c[k] for k in ("estimate", "low", "high", "p_value")}
        except ts.RegressionError:
            pass
    return _result(fit, estimand=estimand, null=f"{term_name} adds nothing once {', '.join(held) or 'the average'} is known",
                   alpha=alpha, common=common, details=details,
                   selection=["the question is whether an association remains once other columns are held fixed",
                              "two least-squares models are compared, one with the term and one without"])


def interaction(y, factor_name: str, factor, moderator_name: str, moderator, *, what: str, alpha: float | None = None) -> dict:
    """Whether the association between `factor` and the outcome differs across `moderator`."""
    alpha = config.HYP_SIGNIFICANCE_ALPHA if alpha is None else alpha
    frame, usable, dropped, excluded = complete_frame(y, {factor_name: factor, moderator_name: moderator})
    estimand = f"how much the association of {factor_name} with {what} differs across {moderator_name}"
    common = dict(sample={"n": int(len(frame)), "excluded": {"rows_with_missing_values": excluded, "columns_dropped": dropped},
                          "exclusion_rule": "rows missing the outcome or either column are left out"},
                  limitations=list(MODEL_LIMITS))
    fail = dict(method="nested_f", method_label="F test of nested least-squares models", design="regression",
                estimand=estimand, alpha=alpha)
    if len(usable) < 2:
        return unavailable(reason="one of the two columns does not vary, or has too many distinct values", **fail, **common)
    reduced, _ = matrix(frame, usable)
    a, _ = design_block(frame, factor_name)
    b, _ = design_block(frame, moderator_name)
    products = [x * z for x in a for z in b]
    full = np.column_stack([reduced] + products)
    need = config.STAT_ROWS_PER_COEFFICIENT * full.shape[1]
    if len(frame) < need:
        return unavailable(reason=f"{len(frame)} complete rows for {full.shape[1]} coefficients: at least {need} are needed",
                           **fail, **common)
    fit = _nested(frame["__y"].to_numpy(float), reduced, full)
    if fit is None:
        return unavailable(reason="some combinations of the two columns never occur, or the model fits exactly",
                           **fail, **common)
    return _result(fit, estimand=estimand, alpha=alpha, common=common,
                   null=f"the association of {factor_name} with {what} is the same at every level of {moderator_name}",
                   selection=["the question is whether one association depends on another column",
                              "the model with product terms is compared with the model without them"],
                   details={"factor": factor_name, "moderator": moderator_name})
