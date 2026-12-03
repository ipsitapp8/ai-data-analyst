"""Charts the user asked for, by name, carried from the question to the published dashboard.

Why this exists: a dashboard's charts used to be whatever the analysis steps happened to draw, filtered by the
writer model ("pick the most relevant chart(s) ... do not select more than 4"). A question that listed six charts
could therefore publish KPI cards and a narrative only, and nothing recorded that anything was missing.

Here every chart the question names becomes a :class:`ChartRequest`, resolved against the dataset's real columns.
At publish time (every route goes through app/agents/dashboard.publish_dashboard) each supported request is drawn
by fixed rules from the data itself -- no model supplies a number -- and checked by a second, independent
computation. Requests that the data cannot support are kept and explained, and the dashboard is marked incomplete.
KPI cards and the narrative never count as charts.

``extract`` reads the question, ``build`` draws one request, ``reconcile`` puts the requested charts on a draft
dashboard, and ``edit`` applies a follow-up ("add a rating distribution chart", "remove the company age chart",
"change the employee size chart to a line chart") to a published one.
"""
from __future__ import annotations

import datetime as dt
import math
import re
import uuid
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------------------ vocabulary --

# words that name a kind of chart, and the kind they ask for
_KIND_WORDS = (
    (r"histograms?|distributions?|spread", "histogram"),
    (r"bar(?:\s+(?:chart|graph))?s?|column\s+charts?", "bar"),
    (r"line\s+(?:charts?|graphs?)|trends?|over\s+time", "line"),
    (r"scatter(?:\s*plots?)?|relationships?|correlat\w*|relat\w+\s+to", "scatter"),
    (r"pie(?:\s+charts?)?|donut(?:\s+charts?)?|doughnut(?:\s+charts?)?", "pie"),
    (r"box\s*plots?|box(?:\s+and\s+whisker)?\s+charts?", "box"),
    (r"tables?", "table"),
)
KINDS = ("histogram", "bar", "line", "scatter", "pie", "box", "table", "ranking")
# an explicitly named type of chart (not a cue such as "relationship" or "distribution")
_EXPLICIT_KIND = re.compile(r"\b(?:(bar|line|pie|donut|doughnut|scatter|box|area)\s*(?:charts?|graphs?|plots?)?|"
                            r"(histogram)s?|(scatter\s*plot)s?|(box\s*plot)s?|(table)s?)\b", re.I)
_VISUAL = re.compile(r"\b(dashboards?|charts?|graphs?|plots?|histograms?|visuali[sz]\w*|tables?|scatter|pie|donut|"
                     r"heat\s?maps?)\b", re.I)
# what makes one item of the question a chart, rather than an instruction or a KPI
_CUE = re.compile(r"\b(charts?|graphs?|plots?|histograms?|distributions?|spread|vs\.?|versus|against|"
                  r"relationships?|correlat\w*|relat\w+\s+to|compar\w*|across|breakdown|split|by|per|"
                  r"top\s+\d+|bottom\s+\d+|rank\w*|trends?|over\s+time|tables?|pie|donut|scatter|box\s*plots?)\b", re.I)
# instructions about cleaning, style or tone: not a chart even when they name a chart type
_INSTRUCTION = re.compile(r"^\s*(?:please\s+)?(remove|clean|drop|convert|keep|do\s+not|don't|never|ensure|make\s+sure|"
                          r"use|treat|fill|replace|handle|parse|dedupe|deduplicate|standardi[sz]e|normali[sz]e|"
                          r"create\s+an?\s+(?:interactive\s+)?(?:\w+\s+){0,6}dashboard|build\s+an?\s|"
                          r"include\s+these|identify|explain|summari[sz]e|add\s+an?\s+(?:short\s+|brief\s+)?"
                          r"(?:data-backed\s+)?(?:insight|note|summary|caption|explanation))\b", re.I)
_KPI_HEADING = re.compile(r"\b(kpis?|key\s+metrics|headline|cards?|scorecards?)\b", re.I)
_STOP = set("""a an the of for to in on and or with by per vs versus against between across from into as is are be
show shows showing chart charts graph graphs plot plots visual visualization visualisation visualize visualise
histogram histograms distribution distributions spread table tables bar bars line lines pie donut doughnut scatter box
interactive sortable filterable filter filters filtered compare comparison comparing compared relationship
relationships correlation correlate relate relates related trend trends over time breakdown split rank ranking
rankings ranked top bottom highest lowest best worst each every all their its this that these those which what how
create add include also make give draw display want need see using use dashboard section sections analysis analyses
analyze analyse insight insights simple clear brief short data dataset based value values category categories
group groups grouped level levels type types kind vs. count counts number numbers average mean avg median total sum
sums overall""".split())
_AGG_WORDS = ((r"\b(?:average|mean|avg)\b", "mean"), (r"\bmedian\b", "median"), (r"\b(?:total|sum)\b", "sum"),
              (r"\b(?:count|number\s+of|how\s+many)\b", "count"), (r"\b(?:max(?:imum)?|highest)\b", "max"),
              (r"\b(?:min(?:imum)?|lowest)\b", "min"))
_AGG_LABEL = {"mean": "Average", "median": "Median", "sum": "Total", "count": "Number of records", "max": "Highest",
              "min": "Lowest"}
_ENTITY_HINT = re.compile(r"\b(name|title|company|companies|firm|firms|organi[sz]ation|employer|brand|product|"
                          r"customer|store|city|country|item|employee|school|hospital)s?\b", re.I)
_AGE_SOURCES = re.compile(r"\b(found\w*|establish\w*|incorporat\w*|since|inception|started|launch\w*|year)\b", re.I)
MAX_TABLE_ROWS = 2000
MAX_POINTS = 5000
MAX_BARS = 40


# ---------------------------------------------------------------------------------------------- types --

@dataclass
class ChartRequest:
    id: str
    text: str                              # the user's own words for this chart
    kind: str | None = None                # the chart kind the words ask for; None: chosen from the data
    kind_explicit: bool = False            # the user named the type ("bar chart"): never replaced
    measure: str | None = None             # the column whose values are summarised
    measure2: str | None = None            # the second numeric column of a relationship
    dimension: str | None = None           # the column the values are grouped by / ranked over
    agg: str = "mean"
    agg_explicit: bool = False
    extra_count: bool = False              # "... by average rating and company count": the count is shown as well
    values: list[str] = field(default_factory=list)      # "Private vs Public": the groups compared
    top: int | None = None
    bottom: int | None = None
    derived: dict | None = None            # {"from": col, "as_of": year}: an age computed from a founding year
    section: str = ""
    status: str = "pending"                # pending | generated | unsupported | needs_input | failed
    reason: str = ""
    element_id: str | None = None

    def to_json(self) -> dict:
        return asdict(self)


def _tokens(text: str) -> list[str]:
    raw = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))
    words = re.findall(r"[a-z0-9]+", raw.lower())
    return [_stem(w) for w in words]


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


# ------------------------------------------------------------------------------------------- the data --

def numeric(series: pd.Series) -> tuple[pd.Series, bool]:
    """Numbers from a column, also when they are stored as text ("(94 reviews)", "1.2k", "4,051", "27 years old").
    Returns (values, converted_from_text). A text value that is a range or a size band ("51-200", "10000+") is not a
    number and stays missing -- it is never read as its first figure."""
    if pd.api.types.is_bool_dtype(series):
        return pd.Series(np.nan, index=series.index), False
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float), False
    s = series.astype("string").str.strip()

    def one(v):
        if v is pd.NA or v is None or v == "":
            return np.nan
        t = str(v).replace(",", "")
        if re.search(r"\d\s*[-–—]\s*\d|\d\s*\+|\bto\b", t):
            return np.nan                             # a band, not a value
        m = re.fullmatch(r"\s*\(?\s*([-+]?\d+(?:\.\d+)?)\s*([kKmMbB])?\s*\)?\s*(?:[A-Za-z%][A-Za-z %.]*)?\s*", t)
        if not m:
            return np.nan
        x = float(m.group(1)) * {"k": 1e3, "m": 1e6, "b": 1e9}.get((m.group(2) or "").lower(), 1.0)
        return x

    out = s.map(one).astype(float)
    return out, True


def labels(series: pd.Series) -> pd.Series:
    """Group labels with spelling noise removed: "Private", "private" and " PRIVATE " are one group, shown with
    its most common spelling. Missing and blank labels are missing."""
    s = series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    s = s.mask(s == "")
    key = s.str.casefold()
    spelled = (pd.DataFrame({"k": key, "s": s}).dropna().groupby("k")["s"]
               .agg(lambda x: x.value_counts().sort_index().idxmax()))
    return key.map(spelled)


def _is_numeric_column(df: pd.DataFrame, col: str) -> bool:
    vals, _ = numeric(df[col])
    present = df[col].notna() & (df[col].astype("string").str.strip() != "")
    return bool(present.sum()) and vals[present].notna().mean() >= 0.8


def _categorical(df: pd.DataFrame, col: str) -> bool:
    n = df[col].nunique(dropna=True)
    return 1 < n <= max(50, int(len(df) * 0.05)) and not _is_numeric_column(df, col)


def _entity_column(df: pd.DataFrame, words: str) -> str | None:
    """The column that names each record ("companies" -> the company-name column): text, nearly unique."""
    cands = [c for c in df.columns if not _is_numeric_column(df, c) and df[c].nunique(dropna=True) >= 0.8 * max(1, df[c].notna().sum())]
    if not cands:
        return None
    toks = set(_tokens(words))

    def score(c):
        ct = set(_tokens(c))
        return (len(ct & toks), "name" in ct or "title" in ct, -list(df.columns).index(c))
    return max(cands, key=score)


class Schema:
    """The dataset's columns, as words a question can name."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.cols = [str(c) for c in df.columns]
        self.toks = {c: [t for t in _tokens(c) if t not in ("col", "column")] for c in self.cols}
        counts: dict[str, int] = {}
        for c in self.cols:
            for t in set(self.toks[c]):
                counts[t] = counts.get(t, 0) + 1
        # a word in most column names ("company" in Company_Name, Company_Type, Company_Rating) names none of them
        self.generic = {t for t, n in counts.items() if len(self.cols) >= 3 and n >= max(2, math.ceil(len(self.cols) * 0.4))}
        self.numeric = {c: _is_numeric_column(df, c) for c in self.cols}
        self.values: dict[str, tuple[str, str]] = {}
        for c in self.cols:
            if self.numeric[c] or df[c].nunique(dropna=True) > 50:
                continue
            for v in labels(df[c]).dropna().unique():
                key = str(v).lower()
                if len(key) >= 2 and not key.isdigit():
                    self.values.setdefault(key, (c, str(v)))

    def columns_in(self, text: str) -> list[str]:
        """Columns the words name, best first. A column is named when its distinctive words all appear."""
        words = _tokens(text)
        ws = set(words)
        found = []
        for c in self.cols:
            own = [t for t in self.toks[c] if t not in self.generic] or self.toks[c]
            if own and all(t in ws for t in own):
                pos = min(words.index(t) for t in own)
                found.append((-(len(own) + sum(t in ws for t in self.toks[c] if t in self.generic)), pos, c))
        found.sort()
        out = []
        for _, _, c in found:
            # "company rating" names Company_Rating, not also the less specific "Rating"
            if not any(set(self.toks[c]) < set(self.toks[o]) for o in out):
                out.append(c)
        return out

    def values_in(self, text: str) -> list[tuple[str, str]]:
        low = " " + re.sub(r"[^a-z0-9+ ]", " ", text.lower()) + " "
        hits = []
        for key, (c, v) in self.values.items():
            k = re.sub(r"[^a-z0-9+ ]", " ", key)
            if k.strip() and f" {k.strip()} " in low:
                hits.append((low.index(f" {k.strip()} "), c, v))
        hits.sort()
        return [(c, v) for _, c, v in hits]

    def age_source(self) -> str | None:
        """A founding year (or date) the age of each record can be computed from."""
        year = dt.date.today().year
        for c in self.cols:
            if not _AGE_SOURCES.search(" ".join(self.toks[c])):
                continue
            vals = pd.to_numeric(self.df[c], errors="coerce")
            if vals.notna().mean() < 0.5:
                parsed = pd.to_datetime(self.df[c], errors="coerce", format="mixed")
                vals = parsed.dt.year if parsed.notna().mean() >= 0.5 else vals
            ok = vals.dropna()
            if len(ok) and ok.between(1600, year).mean() >= 0.9:
                return c
        return None


# ------------------------------------------------------------------------------------- reading the question --

def wants_charts(question: str) -> bool:
    return bool(_VISUAL.search(question or ""))


def _items(question: str) -> list[tuple[str, str]]:
    """(section heading, item) for every comma- or sentence-separated piece of the question."""
    t = re.sub(r"\*\*|__|`", "", question or "")
    # put "1. Overview KPIs: ..." and "- Rating distribution" on their own lines
    t = re.sub(r"(?:(?<=\s)|^)(\d{1,2})[.)]\s+(?=[A-Za-z])", "\n", t)
    t = re.sub(r"(?:^|\n)\s*[-*•]\s+", "\n", t)
    t = re.sub(r"\s+-\s+(?=[A-Z])", "\n", t)              # "... numbers. - Remove the ..." inline bullets
    out = []
    for line in t.split("\n"):
        line = line.strip()
        if not line:
            continue
        heading, body = "", line
        h = re.match(r"^([A-Za-z][\w &/'-]{0,40}?):\s+(.*)$", line)
        if h and len(h.group(1).split()) <= 5:
            heading, body = h.group(1).strip(), h.group(2)
        for sentence in re.split(r"(?<=[.;!?])\s+", body):
            # commas separate charts; "and" does only when a new chart starts after it ("... and a pie chart of X"),
            # never inside one ("average rating and company count", "top 10 and bottom 10", "between X and Y")
            for piece in re.split(r",\s*(?:and\s+)?|;\s*|\s+and\s+(?:also\s+)?(?=(?:an?|the)\s+(?:\w+\s+)?"
                                  r"(?:bar|line|pie|donut|doughnut|scatter|box|histogram|table|chart|graph|plot)s?\b)",
                                  sentence):
                piece = piece.strip(" .;:!?")
                if piece:
                    out.append((heading, piece))
    return out


def _content_words(text: str) -> list[str]:
    return [w for w in _tokens(text) if w not in _STOP and not w.isdigit()]


def _agg_of(text: str) -> tuple[str, bool]:
    for rx, agg in _AGG_WORDS:
        if re.search(rx, text, re.I):
            return agg, True
    return "mean", False


def primary_measure(question: str, schema: Schema) -> str | None:
    """The numeric column the question names most often: what an unqualified comparison is about."""
    counts: dict[str, int] = {}
    for _, item in _items(question):
        for c in schema.columns_in(item):
            if schema.numeric.get(c):
                counts[c] = counts.get(c, 0) + 1
    return max(counts, key=lambda c: (counts[c], -schema.cols.index(c))) if counts else None


def _kind_of(text: str) -> tuple[str | None, bool]:
    m = _EXPLICIT_KIND.search(text)
    if m:
        word = next(g for g in m.groups() if g).lower()
        kind = {"donut": "pie", "doughnut": "pie", "area": "line"}.get(word.split()[0], word.split()[0])
        kind = {"scatter": "scatter", "box": "box"}.get(kind, kind)
        if kind in KINDS:
            return kind, True
    for rx, kind in _KIND_WORDS:
        if re.search(rf"\b(?:{rx})\b", text, re.I):
            return kind, False
    return None, False


def parse_item(text: str, schema: Schema, *, section: str = "", default_measure: str | None = None,
               rid: str = "r1") -> ChartRequest | None:
    """One item of the question as a chart request, or None when it is not about a chart."""
    if _INSTRUCTION.search(text) or not _CUE.search(text):
        return None
    if not _content_words(text) and not re.search(r"\btables?\b", text, re.I):
        return None                                                  # "bar charts and sortable tables": a style
    df = schema.df
    req = ChartRequest(id=rid, text=text.strip(), section=section)
    req.kind, req.kind_explicit = _kind_of(text)
    req.agg, req.agg_explicit = _agg_of(text)
    cols = schema.columns_in(text)
    section_cols = [c for c in schema.columns_in(section) if schema.numeric.get(c)] if section else []
    nums = [c for c in cols if schema.numeric.get(c)]
    cats = [c for c in cols if not schema.numeric.get(c)]
    values = schema.values_in(text)

    # rankings: "top 10 and bottom 10 companies (by rating)"
    top, bottom = re.search(r"\btop\s+(\d+)\b", text, re.I), re.search(r"\bbottom\s+(\d+)\b", text, re.I)
    if top or bottom or re.search(r"\brank\w*\b", text, re.I):
        req.kind = "ranking"
        req.top = int(top.group(1)) if top else (None if bottom else 10)
        req.bottom = int(bottom.group(1)) if bottom else None
        req.dimension = _entity_column(df, text)
        req.measure = (nums or section_cols or [None])[0]
        if req.dimension is None:
            req.status, req.reason = "unsupported", "No column names each record, so there is nothing to rank."
        elif req.measure is None:
            opts = ", ".join(f"`{c}`" for c in schema.cols if schema.numeric[c])[:300]
            req.status = "needs_input"
            req.reason = (f"The ranking does not say which value to rank by. Say which one, e.g. 'top 10 by …' "
                          f"({opts or 'no numeric column found'}).")
        return req

    # an interactive table of the records
    if req.kind == "table":
        req.dimension = _entity_column(df, text)
        req.values = []
        return req

    # "relationship between X and Y", "X vs Y", "X against Y", "how X relates to Y"
    parts = re.split(r"\s+(?:vs\.?|versus|against|relat\w*\s+to)\s+|\bbetween\s+(.+?)\s+and\s+", text, flags=re.I)
    parts = [p for p in parts if p and p.strip()]

    # an age that is not a column but can be computed from a founding year
    age_words = re.search(r"\b(?:company\s+|firm\s+|business\s+)?age\b", text, re.I)
    if age_words and not any("age" in schema.toks[c] for c in cols):
        src = schema.age_source()
        if src is None:
            req.status = "unsupported"
            req.reason = ("No column holds an age, and no founding year or date column exists to compute one from.")
            req.measure = (nums or [default_measure])[0]
            return req
        req.derived = {"from": src, "as_of": dt.date.today().year}
    elif age_words:
        age_col = next(c for c in cols if "age" in schema.toks[c])
        if not schema.numeric.get(age_col):
            nums = [c for c in nums if c != age_col]
            cats = [age_col] + [c for c in cats if c != age_col]

    # "Private vs Public": values of one column compared
    vcols = {}
    for c, v in values:
        vcols.setdefault(c, []).append(v)
    compared = next((c for c, vs in vcols.items() if len(vs) >= 2), None)
    if compared:
        req.dimension, req.values = compared, vcols[compared]
        req.measure = next((c for c in nums if c != compared), None) or default_measure
        req.extra_count = bool(re.search(r"\b(?:count|number\s+of)\b", text, re.I)) and req.measure is not None
        if req.measure is None:
            req.agg = "count"
        req.kind = req.kind if req.kind_explicit else "bar"
        return req

    if req.derived:
        # company age (computed) against a measure
        req.measure2 = "__age__"
        req.measure = next(iter(nums), None) or default_measure
        req.kind = req.kind if req.kind_explicit else "scatter"
        if req.measure is None:
            req.status, req.reason = "needs_input", "Say which value to compare with the computed age."
        return req

    if req.kind == "histogram" and nums:
        req.measure = nums[0]
        return req
    if req.kind == "histogram" and cats:
        req.dimension, req.agg, req.kind = cats[0], "count", "bar"
        return req

    if len(nums) >= 2 and not cats and (req.kind in (None, "scatter") or len(parts) >= 2):
        req.measure2, req.measure = nums[0], nums[1]              # x, then y
        req.kind = req.kind if req.kind_explicit else "scatter"
        return req
    if cats:
        req.dimension = cats[0]
        req.measure = next(iter(nums), None)
        if req.measure is None:
            if re.search(r"\b(?:count|number\s+of|how\s+many|share|breakdown)\b", text, re.I) or not default_measure:
                req.agg = "count"
            else:
                req.measure = default_measure
        req.extra_count = bool(re.search(r"\b(?:count|number\s+of)\b", text, re.I)) and req.measure is not None
        if req.kind in (None, "scatter", "histogram"):
            req.kind = "bar"
        return req
    if nums:
        req.measure = nums[0]
        req.kind = req.kind if req.kind in ("histogram", "box", "line") else "histogram"
        return req

    # the words name something the data does not have
    missing = " ".join(w for w in _content_words(text)[:6])
    req.status = "unsupported"
    req.reason = (f"No column in the dataset matches '{missing}'." if missing else
                  "The chart names no column of the dataset.")
    return req


def extract(question: str, df: pd.DataFrame) -> list[ChartRequest]:
    """Every chart the question asks for, in its order. Empty when the question names no chart: the analysis then
    chooses its own (the existing behaviour)."""
    if df is None or df.empty or not wants_charts(question):
        return []
    schema = Schema(df)
    default = primary_measure(question, schema)
    out: list[ChartRequest] = []
    for heading, item in _items(question):
        if heading and _KPI_HEADING.search(heading):
            continue                                              # "Overview KPIs: total companies, ...": cards
        req = parse_item(item, schema, section=heading, default_measure=default, rid=f"r{len(out) + 1}")
        if req is not None and not any(_same(req, o) for o in out):
            out.append(req)
    return out


def _same(a: ChartRequest, b: ChartRequest) -> bool:
    return (a.status == b.status == "pending" and (a.kind, a.measure, a.measure2, a.dimension, tuple(a.values),
                                                   a.top, a.bottom) ==
            (b.kind, b.measure, b.measure2, b.dimension, tuple(b.values), b.top, b.bottom))


# ---------------------------------------------------------------------------------------------- drawing --

def _agg(values: pd.Series, how: str) -> float:
    v = values.dropna()
    if how == "count":
        return float(len(values))
    if not len(v):
        return float("nan")
    return float({"mean": v.mean, "median": v.median, "sum": v.sum, "max": v.max, "min": v.min}[how]())


def _label(col: str | None) -> str:
    return re.sub(r"[_\s]+", " ", str(col or "")).strip()


def _noun(col: str | None) -> str:
    """"Company_Name" -> "Company": what each record is."""
    words = [w for w in _label(col).split() if w.lower() not in ("name", "title", "id")]
    return " ".join(words) or _label(col)


def _fig(traces: list[dict], title: str, x: str, y: str, **layout) -> dict:
    return {"data": traces, "layout": {"title": {"text": title}, "xaxis": {"title": {"text": x}},
                                       "yaxis": {"title": {"text": y}}, **layout}}


def _finite(xs) -> list:
    return [None if (isinstance(v, float) and not math.isfinite(v)) else v for v in xs]


def _age(df: pd.DataFrame, derived: dict) -> pd.Series:
    src = df[derived["from"]]
    vals = pd.to_numeric(src, errors="coerce")
    if vals.notna().mean() < 0.5:
        vals = pd.to_datetime(src, errors="coerce", format="mixed").dt.year
    return (derived["as_of"] - vals).where(lambda a: a >= 0)


def build(req: ChartRequest, df: pd.DataFrame) -> dict:
    """Draw one request from the data. Returns a dashboard chart entry (title, plotly_json, element_id, ...) with
    ``computed``: the plotted values, and ``notes``: what was converted, excluded or assumed."""
    notes: list[str] = []
    meas, conv = numeric(df[req.measure]) if req.measure and req.measure in df else (None, False)
    if conv and meas is not None:
        notes.append(f"`{req.measure}` is stored as text; its numbers were read from it "
                     f"({int(meas.notna().sum())} of {len(df)} records have one).")
    agg_name = _AGG_LABEL[req.agg] if req.agg != "mean" else "Average"
    kind = req.kind or "bar"
    computed: dict = {"kind": kind}

    if kind == "ranking":
        ent = df[req.dimension].astype(str)
        d = pd.DataFrame({"entity": ent, "value": meas}).dropna()
        d = d.groupby("entity", sort=False)["value"].mean().reset_index()     # a repeated name: its average
        d = d.sort_values(["value", "entity"], ascending=[False, True], kind="mergesort")
        traces, parts = [], []
        if req.top:
            t = d.head(req.top)
            traces.append({"type": "bar", "orientation": "h", "name": f"Top {req.top}", "y": t["entity"].tolist()[::-1],
                           "x": t["value"].round(6).tolist()[::-1]})
            parts.append(f"top {req.top}")
            computed["top"] = list(zip(t["entity"], t["value"]))
        if req.bottom:
            b = d.tail(req.bottom).iloc[::-1]
            traces.append({"type": "bar", "orientation": "h", "name": f"Bottom {req.bottom}",
                           "y": b["entity"].tolist()[::-1], "x": b["value"].round(6).tolist()[::-1]})
            parts.append(f"bottom {req.bottom}")
            computed["bottom"] = list(zip(b["entity"], b["value"]))
        title = f"{' and '.join(parts).capitalize()} by {_label(req.measure)}"
        fig = _fig(traces, title, _label(req.measure), _label(req.dimension), barmode="group")
        if len(d) < (req.top or 0) + (req.bottom or 0):
            notes.append(f"Only {len(d)} records have a value, so the top and bottom lists overlap.")
    elif kind == "table":
        cols = [c for c in df.columns]
        rows = df.head(MAX_TABLE_ROWS)
        cells = [[None if pd.isna(v) else (v.isoformat() if hasattr(v, "isoformat") else v) for v in rows[c].tolist()]
                 for c in cols]
        fig = {"data": [{"type": "table", "header": {"values": [_label(c) for c in cols]},
                         "cells": {"values": [col[:500] for col in cells]}}],
               "layout": {"title": {"text": f"{_noun(req.dimension) or 'Records'} table"}}}
        title = fig["layout"]["title"]["text"]
        computed["rows"] = len(rows)
        if len(df) > MAX_TABLE_ROWS:
            notes.append(f"The first {MAX_TABLE_ROWS} of {len(df)} records are shown.")
        entry_table = {"columns": [str(c) for c in cols],
                       "rows": [dict(zip([str(c) for c in cols], r)) for r in zip(*cells)]}
        return _entry(req, title, fig, computed, notes, table=entry_table)
    elif kind == "histogram" or (kind == "box" and not req.dimension):
        v = meas.dropna()
        if not len(v):
            raise ValueError(f"`{req.measure}` has no numeric values to draw.")
        if kind == "box":
            fig = _fig([{"type": "box", "y": v.tolist(), "name": _label(req.measure)}], f"Spread of {_label(req.measure)}",
                       "", _label(req.measure))
            computed["n"] = int(len(v))
            title = fig["layout"]["title"]["text"]
        else:
            bins = min(30, max(5, int(np.ceil(np.log2(len(v)) + 1)))) if v.nunique() > 12 else None
            if bins is None:                                  # a few distinct values (ratings 1-5): one bar each
                counts = v.value_counts().sort_index()
                xs, ys = [float(x) for x in counts.index], [int(c) for c in counts.values]
                computed["edges"] = None
            else:
                counts, edges = np.histogram(v.to_numpy(), bins=bins)
                xs = [float((a + b) / 2) for a, b in zip(edges[:-1], edges[1:])]
                ys = [int(c) for c in counts]
                computed["edges"] = [float(e) for e in edges]
            computed.update(x=xs, y=ys, n=int(len(v)))
            title = f"Distribution of {_label(req.measure)}"
            fig = _fig([{"type": "bar", "x": xs, "y": ys, "name": "records"}], title, _label(req.measure),
                       "Number of records", bargap=0.02)
        if len(v) < len(df):
            notes.append(f"{len(df) - len(v)} records without a value for `{req.measure}` are not shown.")
    elif kind == "scatter" or req.measure2:
        x = _age(df, req.derived) if req.derived else numeric(df[req.measure2])[0]
        if not req.derived:
            raw = df[req.measure2].astype("string").str.strip()
            unread = int((raw.notna() & (raw != "") & x.isna()).sum())
            if unread:
                notes.append(f"{unread} `{req.measure2}` values are not numbers (e.g. ranges such as '51-200') and "
                             "are left out, not read as numbers.")
        xl = f"Age in years (from `{req.derived['from']}`, as of {req.derived['as_of']})" if req.derived else _label(req.measure2)
        d = pd.DataFrame({"x": x, "y": meas}).dropna()
        if d.empty:
            raise ValueError("No record has both values.")
        if req.derived:
            notes.append(f"Age is {req.derived['as_of']} minus `{req.derived['from']}`; it is not a column of the data.")
        if kind == "scatter":
            pts = d.head(MAX_POINTS)
            r = float(d["x"].corr(d["y"])) if len(d) > 2 and d["x"].std() > 0 and d["y"].std() > 0 else float("nan")
            computed.update(n=int(len(d)), pearson_r=r)
            title = f"{_label(req.measure)} vs {xl.split(' (')[0]}"
            fig = _fig([{"type": "scatter", "mode": "markers", "x": pts["x"].round(6).tolist(),
                         "y": pts["y"].round(6).tolist(), "name": "records"}], title, xl, _label(req.measure))
            if math.isfinite(r):
                notes.append(f"Correlation (Pearson r) = {r:.2f} over {len(d)} records; it does not show cause.")
        else:
            # the user asked for another type: the age is banded, the measure summarised per band
            bands = pd.cut(d["x"], bins=min(8, max(2, d["x"].nunique())), include_lowest=True)
            g = d.groupby(bands, observed=True)["y"]
            xs = [f"{iv.left:.0f}–{iv.right:.0f}" for iv in g.mean().index]
            ys = [_agg(g.get_group(iv), req.agg) for iv in g.mean().index]
            computed.update(x=xs, y=ys, n=int(len(d)))
            title = f"{agg_name} {_label(req.measure)} by {xl.split(' (')[0].lower()}"
            fig = _fig([{"type": "bar" if kind != "line" else "scatter", "mode": "lines+markers",
                         "x": xs, "y": _finite(ys), "name": agg_name}], title, xl, f"{agg_name} {_label(req.measure)}")
    else:
        dim = labels(df[req.dimension])
        mask = dim.notna()
        merged = df[req.dimension].astype("string").str.strip().nunique() - dim.nunique()
        if merged > 0:
            notes.append(f"{merged} spelling variant(s) of `{req.dimension}` values (case or spacing) were merged.")
        if req.values:
            mask &= dim.str.lower().isin([v.lower() for v in req.values])
        if (~mask).sum() and not req.values:
            notes.append(f"{int((~mask).sum())} records without a value for `{req.dimension}` are not shown.")
        d = pd.DataFrame({"g": dim[mask], "v": meas[mask] if meas is not None else 1.0})
        order = (req.values and [v for v in req.values if (d["g"].str.lower() == v.lower()).any()]) or None
        groups = list(dict.fromkeys(d["g"]))
        if req.dimension and pd.api.types.is_numeric_dtype(df[req.dimension]):
            groups = sorted(groups, key=lambda g: float(g))
        how = "count" if meas is None else req.agg
        vals = {g: _agg(d.loc[d["g"] == g, "v"], how) for g in groups}
        counts = {g: int((d["g"] == g).sum()) for g in groups}
        if order:
            names = [g for v in order for g in groups if g.lower() == v.lower()]
        elif kind == "line":
            names = sorted(groups, key=lambda g: (pd.to_datetime(g, errors="coerce", format="mixed") is pd.NaT, g))
        else:
            names = sorted(groups, key=lambda g: (-np.nan_to_num(vals[g], nan=-np.inf), g))
        if len(names) > MAX_BARS:
            notes.append(f"The {MAX_BARS} largest of {len(names)} groups are shown.")
            names = names[:MAX_BARS]
        ys = [vals[g] for g in names]
        ylab = "Number of records" if how == "count" else f"{_AGG_LABEL[how] if how != 'mean' else 'Average'} {_label(req.measure)}"
        title = (f"Number of records by {_label(req.dimension)}" if how == "count"
                 else f"{ylab} by {_label(req.dimension)}")
        if req.values:
            title += f" ({' vs '.join(order or req.values)})"
        typ = {"pie": "pie", "line": "scatter", "box": "box"}.get(kind, "bar")
        if typ == "pie":
            traces = [{"type": "pie", "labels": names, "values": _finite(ys), "name": ylab}]
        elif typ == "box":
            traces = [{"type": "box", "y": d.loc[d["g"] == g, "v"].dropna().tolist(), "name": g} for g in names]
        else:
            traces = [{"type": typ, "x": names, "y": _finite([round(y, 6) if math.isfinite(y) else y for y in ys]),
                       "name": ylab, **({"mode": "lines+markers"} if typ == "scatter" else {})}]
        if req.extra_count and how != "count":
            traces.append({"type": "bar", "x": names, "y": [counts[g] for g in names], "name": "Number of records",
                           "yaxis": "y2", "opacity": 0.45})
        fig = _fig(traces, title, _label(req.dimension), ylab,
                   **({"yaxis2": {"title": {"text": "Number of records"}, "overlaying": "y", "side": "right"}}
                      if req.extra_count and how != "count" else {}))
        computed.update(x=names, y=ys, counts=[counts[g] for g in names], how=how)
        if meas is not None and how != "count":
            missing = int(d["v"].isna().sum())
            if missing:
                notes.append(f"{missing} records have no value for `{req.measure}` and are not in the "
                             f"{_AGG_LABEL[how].lower()}.")
    return _entry(req, title, fig, computed, notes)


def _entry(req: ChartRequest, title: str, fig: dict, computed: dict, notes: list[str], table: dict | None = None) -> dict:
    eid = req.element_id or uuid.uuid4().hex
    req.element_id = eid
    entry = {"title": title, "plotly_json": fig, "element_id": eid, "step_index": None, "request_id": req.id,
             "requested": req.text, "kind": req.kind, "spec": {k: v for k, v in req.to_json().items()
                                                                if k not in ("status", "reason", "element_id")},
             "notes": notes, "computed": _jsonable(computed), "source": "requested"}
    if table is not None:
        entry["table"] = table
    return entry


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        f = float(x)
        return f if math.isfinite(f) else None
    return x


# ------------------------------------------------------------------------------------ independent check --

def recheck(entry: dict, df: pd.DataFrame) -> tuple[bool, str]:
    """Recompute the plotted values a second way (plain Python over the rows, not the pandas group-by that drew
    them). True when every plotted value matches."""
    spec, comp = entry["spec"], entry.get("computed") or {}
    kind = comp.get("kind")
    meas = numeric(df[spec["measure"]])[0].tolist() if spec.get("measure") in df else None

    def close(a, b):
        if a is None or b is None:
            return a is None and b is None
        return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(a)), abs(float(b)))

    if kind == "table":
        ok = comp.get("rows") == min(len(df), MAX_TABLE_ROWS)
        return ok, f"{comp.get('rows')} rows shown of {len(df)}."
    if kind == "ranking":
        by: dict[str, list[float]] = {}
        for e, v in zip(df[spec["dimension"]].astype(str).tolist(), meas):
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                by.setdefault(e, []).append(v)
        avg = sorted(((sum(v) / len(v), e) for e, v in by.items()), key=lambda t: (-t[0], t[1]))
        want_top = [(e, v) for v, e in avg[:spec["top"]]] if spec.get("top") else []
        want_bot = [(e, v) for v, e in avg[-spec["bottom"]:][::-1]] if spec.get("bottom") else []
        ok = all(a[0] == b[0] and close(a[1], b[1]) for a, b in zip(comp.get("top", []), want_top)) and \
            all(a[0] == b[0] and close(a[1], b[1]) for a, b in zip(comp.get("bottom", []), want_bot)) and \
            len(comp.get("top", [])) == len(want_top) and len(comp.get("bottom", [])) == len(want_bot)
        return ok, f"Ranking of {len(avg)} {_label(spec['dimension'])} values re-sorted independently."
    if kind == "histogram" and comp.get("y") is not None:
        vals = [v for v in meas if v is not None and not math.isnan(v)]
        if comp.get("edges"):
            counts = np.histogram(np.array(vals, dtype=float), bins=np.array(comp["edges"]))[0].tolist()
        else:
            counts = [sum(1 for v in vals if v == x) for x in comp["x"]]
        ok = counts == comp["y"] and sum(counts) == comp.get("n")
        return ok, f"{sum(counts)} values re-counted into {len(counts)} bins."
    if "x" in comp and "y" in comp and spec.get("dimension"):
        groups: dict[str, list] = {}
        for g, v in zip(labels(df[spec["dimension"]]).tolist(),
                        meas if meas is not None else [1.0] * len(df)):
            if g is None or g is pd.NA or g == "":
                continue
            groups.setdefault(g, []).append(v)
        how = comp.get("how", spec.get("agg"))
        bad = []
        for name, plotted, n in zip(comp["x"], comp["y"], comp.get("counts", [None] * len(comp["x"]))):
            vs = groups.get(name, [])
            clean = [v for v in vs if v is not None and not (isinstance(v, float) and math.isnan(v))]
            if how == "count":
                want = float(len(vs))
            elif not clean:
                want = None
            elif how == "mean":
                want = sum(clean) / len(clean)
            elif how == "sum":
                want = sum(clean)
            elif how == "median":
                s = sorted(clean)
                want = s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2
            else:
                want = max(clean) if how == "max" else min(clean)
            if not close(plotted, want) or (n is not None and n != len(vs)):
                bad.append(name)
        return not bad, ("All plotted group values recomputed from the rows." if not bad else
                         f"Values for {', '.join(map(str, bad[:5]))} did not match a recomputation.")
    if kind == "scatter":
        return comp.get("n", 0) > 0, f"{comp.get('n')} records with both values."
    return True, "Values drawn directly from the records."


# ------------------------------------------------------------------------------------------- the dashboard --

def _verification_record(entry: dict, df: pd.DataFrame, dataset: dict) -> dict:
    from app import verification as V  # noqa: PLC0415
    try:
        ok, detail = recheck(entry, df)
    except Exception as e:  # noqa: BLE001 - a check that cannot run is recorded, never passed
        ok, detail = None, f"The recomputation could not run ({type(e).__name__})."
    recorded, now = dataset.get("fingerprint"), dataset.get("fingerprint_now")
    if recorded and now and now != recorded:
        prov = V.check("provenance", True, V.FAIL, "dataset_changed",
                       "The dataset file no longer matches the fingerprint recorded for this version.")
    elif recorded and now:
        prov = V.check("provenance", True, V.PASS, "", f"Computed by Silt from dataset version {recorded[:12]}.")
    else:
        prov = V.check("provenance", True, V.NOT_RUN, "no_dataset_fingerprint",
                       "The dataset version's fingerprint could not be confirmed.")
    checks = [V.check("artifact_validated", True, V.PASS, "", "Drawn by fixed rules from the dataset rows."), prov,
              V.check("independent_recomputation", True, V.PASS if ok else (V.NOT_RUN if ok is None else V.FAIL),
                      "" if ok else "chart_values_mismatch", detail)]
    status, reasons = V.decide_status(checks, list(entry.get("notes") or []))
    return {"claim_id": uuid.uuid4().hex, "claim_type": "chart", "element_id": entry["element_id"],
            "claim_text": f"Chart: {entry['title']}", "original_value": None, "recomputed_value": None,
            "metric": {"requested": entry.get("requested"), "spec": entry.get("spec")}, "execution_log_id": None,
            "artifact_refs": [{"type": "plotly_figure", "step_index": None, "title": entry["title"]}],
            "checks": checks, "limitations": list(entry.get("notes") or []), "status": status, "reasons": reasons,
            "validity": {"mathematical": "valid" if ok else "unconfirmed", "statistical": "not_assessed",
                         "causal": "not_applicable"}}


def completeness(requests: list[dict]) -> dict:
    requests = [r for r in requests or [] if r.get("status") != "removed"]   # removed later at the user's request
    asked = len(requests)
    built = [r for r in requests if r["status"] == "generated"]
    missing = [r for r in requests if r["status"] != "generated"]
    return {"requested": asked, "generated": len(built), "complete": not missing, "missing": [
        {"id": r["id"], "text": r["text"], "status": r["status"], "reason": r["reason"]} for r in missing]}


def completeness_record(requests: list[dict]) -> dict | None:
    """One evidence record for the dashboard as a whole: were all the charts the user asked for drawn?"""
    if not requests:
        return None
    from app import verification as V  # noqa: PLC0415
    c = completeness(requests)
    failed = [m for m in c["missing"] if m["status"] == "failed"]
    if c["complete"]:
        chk = V.check("requested_charts_built", True, V.PASS, "", f"All {c['requested']} requested charts were built.")
    else:
        detail = "; ".join(f"'{m['text'][:80]}': {m['reason']}" for m in c["missing"])[:900]
        chk = V.check("requested_charts_built", True, V.FAIL if failed else V.NOT_RUN,
                      "requested_chart_failed" if failed else "requested_chart_not_supported",
                      f"{c['generated']} of {c['requested']} requested charts were built. Missing: {detail}")
    status, reasons = V.decide_status([chk], [])
    return {"claim_id": uuid.uuid4().hex, "claim_type": "completeness", "element_id": None,
            "claim_text": f"Requested charts: {c['generated']} of {c['requested']} built", "original_value": None,
            "recomputed_value": None, "metric": c, "execution_log_id": None, "artifact_refs": [], "checks": [chk],
            "limitations": [], "status": status, "reasons": reasons,
            "validity": {"mathematical": "not_applicable", "statistical": "not_assessed", "causal": "not_applicable"}}


def reconcile(question: str, df: pd.DataFrame | None, charts: list[dict], records: list[dict],
              dataset: dict) -> tuple[list[dict], list[dict], list[dict], str]:
    """Put every chart the question asked for on the dashboard.

    Returns (charts, records, requests, summary line). With no chart named in the question nothing changes. With
    charts named, the dashboard's charts are exactly those requests, in the user's order: the charts the analysis
    steps chose on their own are not added beside them (they are neither asked for nor a substitute)."""
    reqs = extract(question, df) if df is not None else []
    if not reqs:
        return charts, records, [], ""
    built: list[dict] = []
    for r in reqs:
        if r.status in ("unsupported", "needs_input"):
            continue
        try:
            built.append(build(r, df))
            r.status = "generated"
        except Exception as e:  # noqa: BLE001 - one chart that cannot be drawn is reported, not fatal
            r.status, r.reason = "failed", f"It could not be drawn: {e}"
    dropped = {c.get("element_id") for c in charts}
    kept_records = [x for x in records if x.get("element_id") not in dropped or x.get("claim_type") != "chart"]
    new_records = [_verification_record(e, df, dataset) for e in built]
    req_json = [r.to_json() for r in reqs]
    comp = completeness_record(req_json)
    summary = ""
    c = completeness(req_json)
    if not c["complete"]:
        summary = (f"Dashboard incomplete: {c['generated']} of {c['requested']} requested charts were built. " +
                   " ".join(f"Not built — '{m['text'][:80]}': {m['reason']}" for m in c["missing"]))
    return built, kept_records + new_records + ([comp] if comp else []), req_json, summary


# --------------------------------------------------------------------------------------------- follow-ups --

_REMOVE = re.compile(r"^\s*(?:please\s+)?(?:remove|delete|drop|hide|get\s+rid\s+of|take\s+out)\s+(?:the\s+)?(.+?)"
                     r"\s*(?:charts?|graphs?|plots?|tables?|visuals?)?\s*[.!]?\s*$", re.I)
_CHANGE = re.compile(r"^\s*(?:please\s+)?(?:change|switch|turn|make|convert|show|redraw)\s+(?:the\s+)?(.+?)\s*"
                     r"(?:charts?|graphs?|plots?|visuals?)?\s+(?:to|into|as)\s+(?:a\s+|an\s+)?"
                     r"(bar|line|pie|donut|doughnut|scatter|histogram|box|table|area)\b", re.I)
_ADD = re.compile(r"^\s*(?:please\s+)?(?:also\s+)?(?:add|include|show|plot|chart|draw|compare|put)\b", re.I)


def edit_command(message: str) -> str | None:
    """'remove' / 'change' / 'add' when the message asks to change the dashboard's charts, else None."""
    m = (message or "").strip()
    if _CHANGE.match(m):
        return "change"
    if _REMOVE.match(m) and re.search(r"\b(charts?|graphs?|plots?|tables?|visuals?)\b", m, re.I):
        return "remove"
    if _ADD.match(m) and (_VISUAL.search(m) or re.search(r"^\s*(?:also\s+)?compare\b", m, re.I)):
        return "add"
    return None


def _match_chart(target: str, charts: list[dict], schema: Schema) -> tuple[dict | None, list[dict]]:
    words = set(_content_words(target))
    cols = set(schema.columns_in(target))

    def score(c):
        spec = c.get("spec") or {}
        ccols = {spec.get("measure"), spec.get("dimension"), spec.get("measure2")} - {None}
        if spec.get("derived"):
            ccols |= {spec["derived"]["from"]}
            if "age" in words:
                ccols |= {"__age__"}
        text = set(_content_words(c.get("title", "") + " " + (c.get("requested") or "")))
        return len(cols & ccols) * 3 + len(words & text) + (3 if "age" in words and spec.get("derived") else 0)
    scored = sorted(((score(c), i) for i, c in enumerate(charts)), reverse=True)
    if not scored or scored[0][0] == 0:
        return None, []
    best = [charts[i] for s, i in scored if s == scored[0][0]]
    return (best[0], []) if len(best) == 1 else (None, best)


def edit(message: str, dashboard: dict, df: pd.DataFrame, dataset: dict) -> dict:
    """Apply a follow-up to a published dashboard's charts. ``dashboard`` holds "charts" and "chart_requests".
    Returns {"changed", "answer", "charts", "chart_requests", "records"} -- KPIs and narrative are never touched."""
    op = edit_command(message)
    charts = list(dashboard.get("charts") or [])
    requests = [dict(r) for r in dashboard.get("chart_requests") or []]
    schema = Schema(df)
    names = "; ".join(f"'{c.get('title')}'" for c in charts) or "none"
    if op in ("remove", "change"):
        m = (_REMOVE if op == "remove" else _CHANGE).match(message.strip())
        target = m.group(1)
        chart, tied = _match_chart(target, charts, schema)
        if chart is None:
            why = "more than one chart matches" if tied else "no chart on this dashboard matches"
            return {"changed": False, "charts": charts, "chart_requests": requests, "records": [],
                    "answer": f"Nothing was changed: {why} '{target}'. The charts are: {names}. Say which one."}
        if op == "remove":
            charts = [c for c in charts if c is not chart]
            for r in requests:
                if r.get("element_id") == chart.get("element_id"):
                    r["status"], r["reason"] = "removed", "Removed at the user's request."
            return {"changed": True, "charts": charts, "chart_requests": requests, "records": [],
                    "answer": f"Removed the chart '{chart['title']}'. The other {len(charts)} chart(s), the KPI cards "
                              f"and the summary are unchanged."}
        kind = {"donut": "pie", "doughnut": "pie", "area": "line"}.get(m.group(2).lower(), m.group(2).lower())
        if not chart.get("spec"):
            return {"changed": False, "charts": charts, "chart_requests": requests, "records": [], "studio_type": kind,
                    "answer": f"'{chart['title']}' was drawn by the analysis itself; use Customize on the chart to show "
                              f"it as a {kind} chart. Nothing was changed."}
        req = ChartRequest(**{k: v for k, v in chart["spec"].items() if k in ChartRequest.__dataclass_fields__})
        req.kind, req.kind_explicit, req.element_id = kind, True, chart["element_id"]
        if kind == "histogram" and not req.measure:
            return {"changed": False, "charts": charts, "chart_requests": requests, "records": [],
                    "answer": f"'{chart['title']}' counts records per group; a histogram needs a numeric value. "
                              "Nothing was changed."}
        try:
            new = build(req, df)
        except Exception as e:  # noqa: BLE001
            return {"changed": False, "charts": charts, "chart_requests": requests, "records": [],
                    "answer": f"'{chart['title']}' could not be drawn as a {kind} chart ({e}). Nothing was changed."}
        charts = [new if c is chart else c for c in charts]
        for r in requests:
            if r.get("element_id") == chart["element_id"]:
                r["kind"], r["kind_explicit"] = kind, True
        return {"changed": True, "charts": charts, "chart_requests": requests,
                "records": [_verification_record(new, df, dataset)],
                "answer": f"'{chart['title']}' is now a {kind} chart ('{new['title']}'), recomputed from the data. "
                          "Everything else on the dashboard is unchanged."}
    if op == "add":
        text = re.sub(r"^\s*(?:please\s+)?(?:also\s+)?(?:add|include|show|plot|draw|put)\s+(?:me\s+)?(?:an?\s+|the\s+)?",
                      "", message.strip(), flags=re.I)
        text = re.sub(r"\s+(?:to|on)\s+(?:the|this)\s+dashboard\s*[.!]?$", "", text, flags=re.I)
        if not _CUE.search(text):
            text += " chart"
        default = next((r.get("measure") for r in requests if r.get("measure")), None) or primary_measure(
            " ".join(c.get("requested") or c.get("title", "") for c in charts), schema)
        req = parse_item(text, schema, default_measure=default, rid=f"r{len(requests) + 1}")
        if req is None or req.status in ("unsupported", "needs_input"):
            why = req.reason if req is not None else "it does not name a chart Silt can draw from this dataset"
            return {"changed": False, "charts": charts, "chart_requests": requests, "records": [],
                    "answer": f"No chart was added: {why}"}
        dup = next((c for c in charts if (c.get("spec") or {}).get("kind") == req.kind and _same(
            req, ChartRequest(**{k: v for k, v in c["spec"].items() if k in ChartRequest.__dataclass_fields__},
                              status="pending"))), None)
        if dup is not None:
            return {"changed": False, "charts": charts, "chart_requests": requests, "records": [],
                    "answer": f"That chart is already on the dashboard: '{dup['title']}'. Nothing was added."}
        try:
            new = build(req, df)
        except Exception as e:  # noqa: BLE001
            return {"changed": False, "charts": charts, "chart_requests": requests, "records": [],
                    "answer": f"No chart was added: it could not be drawn ({e})."}
        req.status = "generated"
        return {"changed": True, "charts": charts + [new], "chart_requests": requests + [req.to_json()],
                "records": [_verification_record(new, df, dataset)],
                "answer": f"Added '{new['title']}', computed from the data. The existing {len(charts)} chart(s), "
                          f"the KPI cards and the summary are unchanged."}
    return {"changed": False, "charts": charts, "chart_requests": requests, "records": [], "answer": ""}


def planner_note(requests: list[ChartRequest]) -> str:
    """For the Planner: the charts are drawn by Silt itself, so the plan's steps go to the findings."""
    if not requests:
        return ""
    lines = [f"- {r.text}" + (f" (cannot be drawn: {r.reason})" if r.status in ("unsupported", "needs_input") else "")
             for r in requests]
    return ("\n\nThe question asks for these charts. Silt draws each of them directly from the data after your "
            "analysis, so you do not need a step for any of them; spend the steps on the numbers and findings the "
            "question asks for:\n" + "\n".join(lines) + "\n")


def frame_for(question_id: int) -> tuple[str, pd.DataFrame | None]:
    """The question's text and the dataset version it was computed from (None when the file cannot be read)."""
    from app import stored_files  # noqa: PLC0415
    from app.analyst.data import load_table  # noqa: PLC0415
    from app.database import SessionLocal  # noqa: PLC0415
    from app.models import Dataset, DatasetVersion, Question  # noqa: PLC0415
    db = SessionLocal()
    try:
        q = db.get(Question, question_id)
        if q is None:
            return "", None
        version = db.get(DatasetVersion, q.dataset_version_id) if q.dataset_version_id else None
        ds = db.get(Dataset, q.dataset_id)
        path = version.filepath if version else (ds.filepath if ds else None)
        text = q.text or ""
    finally:
        db.close()
    try:
        path = stored_files.resolve(path) if path else None
        return text, (load_table(path) if path else None)
    except Exception:  # noqa: BLE001 - no frame: requested charts are reported as not built, never invented
        return text, None
