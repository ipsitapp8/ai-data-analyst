"""A question in ordinary English -> a plan.

The planner is rule-based, so an investigation never depends on a model. It reads which columns and values the
question names (with a few everyday synonyms), what kind of question it is (the INTENTS registry below), and
either returns a plan naming real columns, asks one focused clarification, or says why the data cannot answer.
It never invents a column, a date or a value, and every reading it had to choose is listed in `assumptions`.

A follow-up passes the parent's plan: what the new question does not mention is carried over (the measure, the
groups being compared, the filters), and what it does mention replaces it.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace

import numpy as np
import pandas as pd

from app.analyst import semantics
from app.analyst.data import _token_matches
from app import column_scale, investigator, revenue
from app.inquiry import catalog as cat
from app.inquiry import measures as derived
from app.inquiry import money as calc
from app.inquiry import readings, vocabulary
from app.inquiry.catalog import GENERIC_TOKENS, SCORE_TOKENS, Catalog, label, numbered_series, series_columns

# intent -> (engine, what it answers)
INTENTS: dict[str, tuple[str, str]] = {
    "driver": ("rows", "Which factors are associated with an outcome, and what explains a difference"),
    "compare": ("rows", "Whether groups differ, by how much, and whether it holds up"),
    "rank": ("rows", "Which group is highest or lowest"),
    "relationship": ("rows", "How two columns move together"),
    "paired": ("rows", "How two measurements of the same records differ"),
    "controlled": ("rows", "Whether a difference remains once other columns are held fixed"),
    "interaction": ("rows", "Whether one factor's effect depends on another"),
    "distribution": ("rows", "How values are spread, in total and by group"),
    "anomaly": ("rows", "Unusual records and unusual combinations"),
    "contribution": ("rows", "How much of a total each segment holds"),
    "segments": ("rows", "Where the weakest segments are"),
    "aggregate": ("rows", "A single summary figure"),
    "quality": ("rows", "Whether the data has problems"),
    "cohort": ("cohort", "Retention and repeat activity by cohort"),
    "funnel": ("cohort", "Stage conversion and drop-off"),
    "temporal_change": ("temporal", "Why a metric differs between two periods"),
    "trend": ("series", "How a metric moved over time"),
    "seasonality": ("series", "Whether a metric repeats with the calendar"),
    "change_point": ("series", "Whether and when a metric shifted"),
}

_Q = {
    "quality": r"data[- ]?quality|data (?:problem|issue|error)s?|quality (?:problem|issue|check)s?|problems? (?:with|in) (?:the|this) "
               r"data|missing (?:value|data)|duplicat|invalid|inconsisten|data completeness|incomplete data|schema|data types?",
    "forecast": r"\bforecast|\bwill .{0,40}\bnext\b|\bpredict (?:next|future)|\bprojection|\bin the future\b|\bnext (?:month|quarter|year|week)",
    "cohort": r"\bcohort|\bretention\b|\bretain|repeat (?:purchase|customer|buyer|activity|order|rate)s?|lifetime value|\bltv\b|\bclv\b|"
              r"\bcome back\b|\breturning customers?\b",
    "funnel": r"\bfunnel|drop[- ]?offs?\b|\bbottleneck|stage conversion|conversion (?:funnel|stage|step)",
    "season": r"\bseason|\bcyclic|\brecurr",
    "changepoint": r"\bsudden|\babrupt|change[- ]?point|when did\b|\bspikes?\b|\bshock\b",
    "trend": r"\btrends?\b|\bover time\b|\brolling\b|\bmoving average\b|\bover the (?:months|weeks|years)\b",
    "period": r"\b(?:last|past|previous|prior|this|current)\s+(?:\d{1,3}\s+)?(?:day|week|month|quarter|year)s?\b|\byesterday\b|\bq[1-4]\b|"
              r"\b(?:in|during|since|after|before|until)\s+(?:january|february|march|april|may|june|july|august|september|october|"
              r"november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b|\b(?:since|after|before)\s+\d{4}-\d{2}(?:-\d{2})?|"
              r"\bbetween\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+and\b|"
              r"\bfrom\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+to\b|"
              r"month[- ]over[- ]month|week[- ]over[- ]week|year[- ]over[- ]year|quarter[- ]over[- ]quarter|\b(?:mom|wow|yoy|qoq)\b|"
              r"(?:since|after|before) a (?:particular|certain|given) date|historical(?:ly)?",
    "change": r"\b(?:decreas\w*|increas\w*|declin\w*|drop(?:ped|ping|s)?|falls?|falling|fallen|fell|rise[sn]?|rising|rose|grow(?:s|ing|n|th)?|"
              r"grew|shr[iau]nk\w*|chang(?:e|ed|es|ing)|worsen\w*|improved|improving|(?:get|gets|getting|got) (?:worse|better)|"
              r"(?:went|gone|going|been|is|are) (?:up|down))\b",
    "effect": r"^\s*(?:does|do|did|can|could|will|would|is|are)\b.*\b(?:affect\w*|impact\w*|influenc\w*|increase|decrease|reduce|"
              r"improve|raise|lower|boost|hurt|help|make (?:a|any) difference|matter|have (?:a|an|any) (?:effect|association))",
    "controlled": r"control(?:ling|led)? for|after (?:accounting|adjusting|controlling)|account(?:ing)? for\b(?!.{0,15}most)|adjust(?:ing|ed)? for|"
                  r"holding .{1,60}?(?:constant|fixed)|confound|still (?:hold|remain|exist|appl|true|differ|there)|remains? (?:after|once|when)|"
                  r"independent(?:ly)? of|regardless of",
    "interaction": r"\binteract|depends? on|var(?:y|ies) (?:across|by|between|with)|differ(?:s)? (?:across|by|between) (?:the )?groups|"
                   r"\bmoderat(?:ed by|es|ion|or)\b|\b(?:the )?same (?:for|across|in) (?:all|every|each)\b",
    "relationship": r"relationship|correlat|relat(?:ed|es?) (?:to|with)|\brelate\b|association between|linked\b|link between|move together|connection between",
    "contribution": r"contribut|share of|accounts? for (?:the )?most|make(?:s)? up|pareto|break[- ]?down|decompos|composition|largest part",
    "significance": r"significan|meaningful|real difference|by chance|due to chance|statistically",
    "factor_words": r"\b(?:variable|factor|column|attribute|feature|driver|predictor)s?\b",
    "rank": r"\b(?:which|what|who|where)\b.*\b(?:longest|shortest|oldest|youngest|heaviest|lightest|slowest|fastest|highest|lowest|best|worst|most|least|top|bottom|largest|smallest|biggest|"
            r"under[- ]?perform\w*|weakest|strongest)\b|\brank\b",
    "segments": r"where is the problem|problem areas?|behav\w* differently|behav\w* (?:in a )?different|struggl",
    "driver": r"\bwhy\b|what explains|\bexplain|\bfactors?\b|\bdrivers?\b|\breasons?\b|\bcaus\w+|\bpredict\w*|associated with|influenc\w*|"
              r"\baffect\w*|determin\w+|what is behind|what's behind|\bwhat (?:drives|shapes|matters|makes)\b|\bwhat(?:'s| is) driving\b|"
              r"\bmatters? (?:for|to|most)\b",
    "compare": r"\bdiffer\w*|\bcompar\w*|\bversus\b|\bvs\.?\b|\bthan\b|\bbetween\b|make (?:a|any) difference",
    "anomaly": r"unusual|outliers?\b|anomal|strange|weird|\bodd\b|irregular|suspicious|unexpected|extreme values?",
    "distribution": r"distribut|spread of|how spread|variability|\bvariance\b|\bskew|percentile|quartile|quantile|histogram|standard deviation",
    "aggregate": r"^\s*(?:what(?:'s| is| are)|show(?: me)?|give me|tell me|calculate|how (?:many|much))\b.*\b(?:average|mean|median|total|sum|"
                 r"count|number|maximum|minimum|max|min|percentile|how many|rate|share|percentage|proportion)\b|^\s*how many\b",
    "causal": r"\bcaus\w+|\bbecause of\b|\beffect of\b|\bimpact of\b|\bleads? to\b",
}
_RX = {k: re.compile(v, re.IGNORECASE) for k, v in _Q.items()}
_EDUCATION = re.compile(r"\b(?:students?|pupils?|learners?|academic\w*|schools?|class(?:es|room)?)\b", re.IGNORECASE)
_FAILING = re.compile(r"\b(?:students?|pupils?|learners?|kids|children|people|they|some|many)\b(?:\s+\w+){0,2}?\s+"
                      r"fail(?:s|ed|ing)?\b", re.IGNORECASE)
# Asking how students fare without naming a result: success, or which of them or their groups do better.
_FARING = re.compile(r"\bsucce(?:ed\w*|ss\w*)\b|\bcompar\w*\b|\b(?:do|does|doing|perform\w*) (?:the )?(?:better|best|worse|worst|well)\b",
                     re.IGNORECASE)
# Words that say what is asked, or who the records are about, and so never which column is meant.
_NOT_SUBJECTS = set(("what which who whom where when why how does do did is are was were drive drives driving driver drivers affect affects "
                     "influence influences factor factors explain explains determine determines matter matters make makes shape shapes "
                     "behind most more less least than this that these those with from have has they them their there between across "
                     "among about group groups compare compared comparison student students pupil pupils customer customers employee "
                     "employees people record records row rows value values high higher highest low lower lowest best worst better worse "
                     "rank show tell give data column columns each every some many much very difference different").split())
_ANY_GROUPS = re.compile(r"differ\w*\s+(?:across|by|between|among)\s+(?:the |different )?groups", re.IGNORECASE)
_LOW = re.compile(r"\b(?:shortest|shorter|slowest|lightest|youngest|low|lower|lowest|poor|poorly|poorer|bad|badly|worse|worst|weak|weaker|weakest|under[- ]?perform\w*|"
                  r"struggl\w*|less|least|fewer|small(?:er|est)?|below)\b", re.IGNORECASE)
_HIGH = re.compile(r"\b(?:longest|longer|oldest|heaviest|fastest|high|higher|highest|good|better|best|strong|stronger|strongest|more|most|large(?:r|st)?|big(?:ger|gest)?|top|above)\b",
                   re.IGNORECASE)
_FILTER_LEAD = r"(?:only|just|among(?:st)?|within|for only|restricted to|limit(?:ed)? to|filter(?:ed)? (?:to|by)|excluding all but)"
_SAME_GROUPS = re.compile(r"\bsame (?:two )?(?:groups?|comparison|students|customers|segments|people|records)\b|\b(?:those|these) (?:two )?groups\b|"
                          r"\bthat comparison\b|\bbetween (?:them|those|these)\b|\bthe two groups\b|\bselected groups\b", re.IGNORECASE)
_NARROWS = re.compile(r"\s*(?:(?:and|now|also|then|so|ok|okay)[ ,]+)*(?:what about|how about|same for|only|just|for|among|within)\b",
                      re.IGNORECASE)
_ONLY_THESE = re.compile(r"\s*(?:(?:and|now|also|then|so|ok|okay)[ ,]+)*(?:(?:what|how) about )?(?:(?:only|just) )?(?:for|among|within)\b",
                         re.IGNORECASE)
_CLEAR_FILTERS = re.compile(r"\b(?:all (?:students|records|rows|customers|employees|data|of them)|everyone|remove (?:the )?filters?|"
                            r"no filters?|without (?:the )?filter)\b", re.IGNORECASE)
_WEAK_VALUES = {"yes", "no", "none", "other", "true", "false", "unknown", "all", "new", "old", "high", "low", "medium", "total",
                "standard", "a", "an", "the", "some", "many", "more", "less", "best", "worst", "top", "open", "on", "off"}
# Everyday words for a measure columns may name differently. Used only when no column matches the word itself.
SYNONYMS = [
    {"expense", "cost", "expenditure", "spend", "spending", "opex", "outlay"},
    {"revenue", "sale", "turnover", "takings", "gmv", "income"},
    {"profit", "earning", "margin"},
    {"salary", "pay", "wage", "compensation"},
    {"math", "maths", "mathematic", "mathematical"},
    {"gender", "sex"},
    {"employee", "staff", "worker"},
    {"department", "dept", "division"},
    {"productivity", "productive", "output", "throughput", "efficiency", "unproductive"},
    {"customer", "client", "buyer", "shopper"},
    {"workload", "hour", "caseload", "ticket", "task"},
    {"region", "area", "territory", "zone"},
    {"product", "item", "sku"},
    {"discount", "markdown", "rebate"},
    {"churn", "attrition", "churned", "left", "leaver"},
    {"absence", "absent", "absenteeism"},
    {"satisfaction", "csat", "nps"},
]
# Words that compare. A column named with one of them ("higher", "more") is meant only when it is quoted or called a column.
COMPARATIVES = {"high", "higher", "highest", "low", "lower", "lowest", "more", "most", "less", "least", "best", "better",
                "worse", "worst", "top", "bottom"}
# School subjects: asking about one that no column is named after must not fall back to some other column.
SUBJECTS = {"math", "maths", "mathematics", "mathematic", "reading", "writing", "science", "english", "history", "geography",
            "physics", "chemistry", "biology", "literature", "economics", "french", "spanish", "german", "portuguese"}
_SEX_WORDS = {"male": ("male", "males", "boy", "boys", "man", "men"),
              "female": ("female", "females", "girl", "girls", "woman", "women")}
# Business measures a question may ask about; when none of its columns exist the question is not answerable.
CONCEPTS_NEEDING_A_COLUMN = {"expense": "expenses or costs", "cost": "expenses or costs", "expenditure": "expenses or costs",
                             "revenue": "revenue or sales", "sale": "revenue or sales", "turnover": "revenue or sales",
                             "profit": "profit", "margin": "margin", "salary": "pay", "wage": "pay",
                             "productivity": "productivity", "productive": "productivity", "discount": "discounts",
                             "churn": "churn", "attrition": "attrition", "satisfaction": "satisfaction",
                             "absence": "absence", "attendance": "attendance", "retention": "retention"}


@dataclass
class Plan:
    question: str
    intent: str = ""
    target: dict | None = None          # {"kind": column|composite|ratio|rate|count, "columns", "label", "agg", ...}
    other: dict | None = None           # the second variable of a relationship or paired comparison
    factor: str | None = None           # the column that defines the groups
    levels: list[str] | None = None     # the groups to compare, when named
    focus: str | None = None            # the one group the question is about ("why is it low in the West")
    direction: str | None = None        # low | high
    stratify: str | None = None         # break the comparison down within this column
    separate: list[str] = field(default_factory=list)   # grouping columns each compared on its own ("by x and by y")
    controls: list[str] = field(default_factory=list)
    candidates: str | None = None       # restrict factor screening: "categorical" | "numeric"
    dimensions: list[str] = field(default_factory=list)   # dimensions the question asks about
    filters: list[dict] = field(default_factory=list)
    time_column: str | None = None
    aggregation: str | None = None      # an aggregation the question asked for
    assumptions: list[str] = field(default_factory=list)
    clarification: dict | None = None   # {"reason", "options": [{"label", "question"}]}
    unanswerable: str | None = None
    claims_cause: bool = False
    parent: int | None = None
    source: str = "rules"
    calculated: dict | None = None      # a column worked out record by record for this investigation (revenue)
    grain: str | None = None            # the calendar period the question lists by: D | W | M | Q | Y
    listing: bool = False               # the figures for each period are asked for, not only whether they trend

    @property
    def engine(self) -> str:
        return INTENTS.get(self.intent, ("none", ""))[0]

    @property
    def ok(self) -> bool:
        return bool(self.intent) and not self.clarification and not self.unanswerable

    def as_dict(self) -> dict:
        d = asdict(self)
        d["engine"] = self.engine
        d["intent_label"] = INTENTS.get(self.intent, ("", ""))[1]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Plan":
        keys = cls.__dataclass_fields__
        return cls(**{k: v for k, v in (d or {}).items() if k in keys})


_SIMPLE = r'(sum|avg|mean|median)\(\s*"((?:[^"\\]|\\.)+)"\s*\)'


def carried_plan(question: str, metric: dict, periods: dict | None = None) -> dict:
    """The plan a follow-up inherits from a finished two-period investigation, read from the metric it actually used
    (which may be an approved definition or one a model proposed) and the periods it compared."""
    formula, name = str(metric.get("formula") or ""), str(metric.get("label") or metric.get("formula") or "")
    one = re.fullmatch(_SIMPLE, formula.strip())
    ratio = re.fullmatch(rf"({_SIMPLE})\s*/\s*({_SIMPLE})", formula.strip())
    if one:
        column = one.group(2).replace('\\"', '"').replace("\\\\", "\\")
        target = {"kind": "column", "columns": [column], "agg": {"avg": "mean"}.get(one.group(1), one.group(1)),
                  "label": label(column), "additive": one.group(1) == "sum"}
    elif ratio:
        top, bottom = ratio.group(3), ratio.group(6)
        target = {"kind": "ratio", "columns": [top, bottom], "agg": "ratio", "label": name, "numerator": ratio.group(1),
                  "denominator": ratio.group(4), "percent": False, "additive": False}
    else:
        target = {"kind": "metric", "columns": [], "agg": "formula", "label": name, "additive": False}
    target.update(formula=formula, metric_label=name)
    periods = periods or {}
    plan = Plan(question=question or name, intent="temporal_change", target=target, filters=list(metric.get("filters") or []),
                time_column=periods.get("time_column")).as_dict()
    if periods.get("a") and periods.get("b"):
        plan["periods"] = {"a": list(periods["a"]), "b": list(periods["b"])}
    return plan


def names_a_period(question: str) -> bool:
    return bool(_RX["period"].search(question or "")) or investigator.names_periods(question or "")


# ------------------------------------------------------------- reading names --

def _words(text: str) -> list[str]:
    text = re.sub(r"(?<=\w)['’]s\b", "", str(text).lower()).replace("’", "").replace("'", "")
    return cat.tokens(text)


def _same(q: str, c: str) -> bool:
    if q == c:
        return True
    if len(c) >= 4 and q.startswith(c) and len(q) - len(c) <= 7:        # mathematic ~ math
        return True
    if len(q) >= 4 and c.startswith(q):                                  # prep ~ preparation
        return True
    return _token_matches(c, q)


def _synonym(q: str, c: str) -> bool:
    return any(q in g and c in g for g in SYNONYMS + vocabulary.MORE_SYNONYMS)


@dataclass
class Hit:
    column: str
    at: list[int]          # question word positions that matched
    score: float           # share of the column's content words matched
    exact: int             # matched words that were spelled as in the column
    note: str = ""         # how the column was read, when the question does not spell its name

    @property
    def first(self) -> int:
        return min(self.at)


def _without_value_names(question: str, catalog: Catalog) -> str:
    """The question with recorded values of several words blanked out: "United Kingdom" names a country, not a column
    called UnitPrice. Word for word, so positions still line up; a phrase that is also part of a column's name stays."""
    names = [f" {_norm_text(c).strip()} " for c in catalog.columns]
    phrases = {str(v).strip() for d in catalog.dimensions for v in catalog.col(d).values}
    lowered = question.lower()
    for phrase in sorted(phrases, key=len, reverse=True):
        if phrase.lower() not in lowered or not 2 <= len(phrase.split()) <= 8 or any(f" {_norm_text(phrase).strip()} " in n for n in names):
            continue
        pattern = rf"(?<![\w]){re.escape(phrase)}(?![\w])"
        question = re.sub(pattern, lambda m: re.sub(r"[A-Za-z0-9]+", "zz", m.group()), question, flags=re.IGNORECASE)
    return question


def _without_column_names(question: str, catalog: Catalog) -> str:
    """The question with column names of several words blanked out: asking about "default payment next month" is not
    asking for a forecast."""
    for c in sorted(catalog.columns, key=len, reverse=True):
        for name in {str(c), label(str(c))}:
            if len(name.split()) > 1 or "_" in name:
                question = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", question, flags=re.IGNORECASE)
    return question


def _without_grouping_names(question: str, catalog: Catalog) -> str:
    """Also blanks a one-word column name used as a grouping: "between Seasons groups" or "by season" names the column,
    and asks nothing about a seasonal pattern."""
    for c in catalog.columns:
        stem = str(c)[:-1] if len(str(c)) > 3 and str(c).lower().endswith("s") else str(c)
        name = re.escape(stem) + "(?:s|es)?"
        question = re.sub(rf"(?i)(?<!\w){name}(?=\s+groups?\b)|(?:(?<=\bby )|(?<=\bbetween )|(?<=\bacross )|(?<=\bper )|"
                          rf"(?<=\bwhich )|(?<=\beach )){name}(?!\w)", " ", question)
    return question


def own_words(question: str, columns) -> str:
    """The question without the names of the columns it mentions, so that a column called "Reason for absence" or
    "Seasons" is not read as asking for reasons or for a seasonal pattern."""
    named = SimpleNamespace(columns=[str(c) for c in columns])
    return _without_grouping_names(_without_column_names(question or "", named), named)


_ORDINAL = r"\b(final|last|latest|first|initial)\s+([a-z]+)(?:\s+([a-z]+))?"
_OWNED = (r"\b(?P<owner>[a-z]{3,})['\u2019]s\s+(?P<noun>[a-z]{3,})", r"\b(?P<noun>[a-z]{3,})\s+of\s+(?:the\s+)?(?P<owner>[a-z]{3,})")


def _positions(q: list[str], phrase: str) -> list[int]:
    words = _words(phrase)
    for i in range(len(q) - len(words) + 1):
        if q[i:i + len(words)] == words:
            return list(range(i, i + len(words)))
    return []


def described_columns(question: str, catalog: Catalog, q: list[str]) -> list[Hit]:
    """Columns a question describes without spelling them, read from how the dataset names its own columns. Nothing here
    knows any particular dataset: a reading needs the naming pattern to be present and exactly one column to fit it.

    * the first or last of a numbered series: "final grade" when the columns are G1, G2, G3;
    * an owner's attribute abbreviated as initial + stem, with a sibling for another owner: "mother's education" when
      the columns are Medu and Fedu."""
    found: list[Hit] = []
    own_words = {t for c in catalog.columns.values() for t in c.tokens}
    series = cat.numbered_series(catalog)
    members_ = {n for s in series for n in s}
    spelled = {t for c in catalog.columns.values() if c.name not in members_ for t in c.tokens}
    for m in re.finditer(_ORDINAL, question, re.IGNORECASE):
        which = m.group(1).lower()
        for k in (2, 3):                    # "final grade", or with a word between: "final period grade"
            noun = (cat.tokens(m.group(k) or "") or [""])[0]
            if not noun or noun in spelled:
                continue
            fits = []
            for members in series:
                prefix = re.fullmatch(r"(.*?)[ _]?\d+", members[0]).group(1).lower().strip(" _")
                if noun == prefix or (noun.startswith(prefix) and (len(prefix) >= 3 or noun in cat.SCORE_TOKENS)):
                    fits.append(members)
            phrase = question[m.start():m.end(k)]
            at = _positions(q, phrase)
            if len(fits) != 1 or not at:
                continue
            ordered = sorted(fits[0], key=lambda n: int(re.search(r"\d+$", n).group()))
            chosen = ordered[0] if which in ("first", "initial") else ordered[-1]
            found.append(Hit(chosen, at, 1.0, len(at), note=(
                f"Read “{phrase}” as the column {chosen}, the {'first' if chosen == ordered[0] else 'last'} of the numbered "
                f"columns {', '.join(ordered)}. Name another column if that is not what was meant.")))
            break
    short = {c.lower(): c for c in catalog.columns if re.fullmatch(r"[A-Za-z]{4,12}", str(c))}
    for pattern in _OWNED:
        for m in re.finditer(pattern, question, re.IGNORECASE):
            owner, noun = m.group("owner").lower(), m.group("noun").lower()
            if owner in own_words:
                continue
            fits = [low for low in short if low[0] == owner[0] and len(low) - 1 >= 3 and noun.startswith(low[1:])
                    and any(other != low and other[1:] == low[1:] for other in short)]
            at = _positions(q, m.group(0))
            if len(fits) != 1 or not at or any(set(at) & set(h.at) for h in found):
                continue
            chosen = short[fits[0]]
            siblings = sorted(short[o] for o in short if o != fits[0] and o[1:] == fits[0][1:])
            found.append(Hit(chosen, at, 1.0, len(at), note=(
                f"Read “{m.group(0)}” as the column {chosen} (an initial and an abbreviation, alongside "
                f"{', '.join(siblings)}). Name another column if that is not what was meant.")))
    return found


_NESTED = re.compile(r"\b(?:within|inside|for each|in each|for every|per|broken down|combinations?|combined|interact\w*|"
                     r"depend\w*|differs? (?:by|across|between)|cross(?:ed)?)\b", re.IGNORECASE)
_JOINING = {"and", "also", "by", "across", "then", "as", "well", "plus", "or", "separately", "the", "their", "between", "a", "an"}


def separate_groupings(question: str, hits: list[Hit], dims: list[str]) -> list[str]:
    """The grouping columns a question asks to compare one at a time: "by gender and by lunch", "by gender and lunch",
    "across region, product and channel". Words that nest one inside another ("within", "for each") mean otherwise."""
    if len(dims) < 2 or _NESTED.search(question):
        return []
    placed = sorted((h for h in hits if h.column in dims), key=lambda h: h.first)
    if len(placed) != len(dims):
        return []
    words = _words(question)
    if not set(words[max(0, placed[0].first - 3):placed[0].first]) & {"by", "across", "between"}:
        return []
    for before, after in zip(placed, placed[1:]):
        if not set(words[max(before.at) + 1:after.first]) <= _JOINING:
            return []
    return [h.column for h in placed][:6]


def named_in_part(question: str, catalog: Catalog) -> tuple[list[str], list[str]]:
    """(columns, words): the columns whose names carry a word the question uses, for a question that matched no column well
    enough to choose one -- "prices" for a column called "house price of unit area". One column can be taken as meant; several
    are for the user to choose between."""
    usable = [c for c in dict.fromkeys(catalog.measures + catalog.dimensions)]
    columns: list[str] = []
    words: list[str] = []
    for word in _words(question):
        if len(word) < 4 or word in _NOT_SUBJECTS or word in SCORE_TOKENS:
            continue
        found = [c for c in usable if any(t not in GENERIC_TOKENS and len(t) >= 4 and (_same(word, t) or _synonym(word, t))
                                          for t in catalog.col(c).tokens)]
        if found:
            words.append(word)
            columns += [c for c in found if c not in columns]
    return columns, words


def column_hits(question: str, catalog: Catalog) -> tuple[list[Hit], list[list[str]]]:
    """The columns a question names, and sets of columns one phrase names equally (ambiguous)."""
    question = _without_value_names(question, catalog)
    q = _words(question)
    owners: dict[str, int] = {}
    for c in catalog.columns.values():
        for t in set(c.tokens):
            owners[t] = owners.get(t, 0) + 1

    # A word that spells another column's whole name is that column's: "const" is not an abbreviation of "cost" when the
    # data has a column called const (even a constant one, which is no use as a measure but is still what was named).
    spelled_whole = {}
    for other in catalog.columns.values():
        if len(other.tokens) == 1 and len(other.tokens[0]) >= 3:
            spelled_whole[other.tokens[0]] = other.name

    def claimed_elsewhere(col, word: str) -> bool:
        owner = spelled_whole.get(word)
        return owner is not None and owner != col.name and word not in col.tokens

    def match(col, synonyms: bool) -> Hit | None:
        units = vocabulary.unit_tokens(col.name)
        content = [t for t in col.tokens if t not in GENERIC_TOKENS and t not in units] or col.tokens
        # two words of a name said as one: "workload" for "Work load Average/day"
        joined = {t for a, b in zip(content, content[1:]) for t in (a, b) if a + b in q}
        at, found, exact = [], 0, 0
        for t in content:
            if t in ("of", "the", "a", "per"):
                continue
            pos = [i for i, w in enumerate(q) if not claimed_elsewhere(col, w)
                   and (_same(w, t) or _synonym(w, t) if synonyms else _same(w, t))]
            if t in joined:
                pos += [i for i, w in enumerate(q) if any(w == a + b and t in (a, b) for a, b in zip(content, content[1:]))]
            if pos:
                found += 1
                exact += any(q[i] == t for i in pos)
                at += pos
        if not found:
            return None
        generic_at = [i for i, w in enumerate(q) for t in col.tokens
                      if t in GENERIC_TOKENS and w == t and t not in ("of", "the", "a", "per", "in", "and", "to", "by")]
        score = found / len(content)
        matches = (lambda w, t: _same(w, t) or _synonym(w, t)) if synonyms else _same
        distinctive = any(owners.get(t) == 1 and len(t) >= 4 and any(matches(w, t) for w in q) for t in content)
        if score < 1 and not (found >= 2 or (score >= 0.5 and distinctive)):
            return None
        return Hit(col.name, sorted(set(at + [i for i in generic_at if any(abs(i - j) <= 1 for j in at)])), score, exact)

    def compound(col) -> Hit | None:
        """Two words written as one name: "G 3" for G3, "school support" for a column abbreviated "schoolsup"."""
        if len(col.tokens) != 1:
            return None
        t = col.tokens[0]
        for i in range(len(q) - 1):
            joined = q[i] + q[i + 1]
            if (joined == t and any(ch.isdigit() for ch in t)) or \
                    (len(t) >= 5 and joined.startswith(t) and len(t) - len(q[i]) >= 3 and len(joined) - len(t) <= 5):
                return Hit(col.name, [i, i + 1], 1.0, 2)
        return None

    def spelled_out(col) -> bool:
        if not col.tokens or not set(col.tokens) <= COMPARATIVES:
            return True
        name = re.escape(col.name)
        return bool(re.search(rf"[\"'`]{name}[\"'`]|\(use {name}\)|\b{name}\s+(?:column|field|flag|variable)\b",
                              question, re.IGNORECASE))

    usable = [c for c in catalog.columns.values() if c.kind != "constant" and spelled_out(c)]
    hits = [h for c in usable for h in [compound(c) or match(c, False)] if h]
    described = [h for h in described_columns(question, catalog, q) if h.column not in {x.column for x in hits}]
    if described:                       # the description claims its words: "education" in it names no other column
        claimed = {i for h in described for i in h.at}
        hits = described + [h for h in hits if not set(h.at) <= claimed]
    used = {i for h in hits for i in h.at}
    for c in usable:
        if any(h.column == c.name for h in hits):
            continue
        h = match(c, True)
        if h and not set(h.at) & used:
            hits.append(h)
    hits.sort(key=lambda h: (-len(h.at), -h.score, -h.exact, h.first))
    chosen: list[Hit] = []
    ambiguous: list[list[str]] = []
    for h in hits:
        covered = [k for k in chosen if set(h.at) <= set(k.at)]
        if not covered:
            chosen.append(h)
            continue
        k = covered[0]
        if set(k.at) == set(h.at) and abs(k.score - h.score) < 1e-9 and k.exact == h.exact:
            group = next((g for g in ambiguous if k.column in g), None)
            if group:
                group.append(h.column)
            else:
                ambiguous.append([k.column, h.column])
    # a word two or more measures share ("revenue" for gross and net revenue) that no column was matched on
    taken = {i for h in chosen for i in h.at}
    for i, word in enumerate(q):
        if i in taken:
            continue
        def carrying(matches) -> list[str]:
            return [c.name for c in catalog.columns.values() if c.name in catalog.measures
                    and any(t not in GENERIC_TOKENS and len(t) >= 4 and matches(word, t) for t in c.tokens)]

        sharing = carrying(_same)
        if len(sharing) >= 2:          # the choice offered includes columns that say it another way ("absenteeism")
            sharing = [c for c in carrying(_synonym) if c not in sharing] + sharing
        if len(sharing) >= 2 and not any(set(sharing) <= set(g) for g in ambiguous):
            ambiguous.append(sharing)
    return sorted(chosen, key=lambda h: h.first), ambiguous


def _norm_text(text: str) -> str:
    text = str(text).lower().replace("’", "'")
    text = re.sub(r"'s\b", "s", text).replace("'", "")
    return " " + " ".join(re.findall(r"[a-z0-9]+", text)) + " "


def value_hits(question: str, catalog: Catalog, named: set[str]) -> dict[str, list[str]]:
    """{dimension: values of it the question names}. Longer values claim their words first, so "some high school"
    is not also read as "high school"."""
    text = _norm_text(question)
    found: list[tuple[int, int, str, str]] = []
    for name in catalog.dimensions:
        col = catalog.col(name)
        sexes = _sex_levels(col)
        for v in col.values:
            nv = _norm_text(v).strip()
            if not nv or nv.isdigit() and col.kind != "year":
                continue
            everyday = _SEX_WORDS.get(sexes.get(v, ""), ())
            weak = nv in _WEAK_VALUES or len(nv) < 2
            if weak and name not in named and not everyday:
                continue
            # "mother's education" is about education, not about the group called "mother"
            if re.search(rf"\b{re.escape(str(v))}['\u2019]s\s+\w", question, re.IGNORECASE):
                continue
            forms = {nv} if not weak or name in named else set()
            forms |= set(everyday)
            if "/" in v and name in named:
                forms |= {_norm_text(p).strip() for p in v.split("/") if len(p.strip()) > 2}
            for form in forms:
                pattern = rf"(?<= ){re.escape(form)}(?:s|es)?(?= )"
                if form in ("a", "i"):
                    # "is there a difference" names no group "a": the letter must follow the column's name or be paired
                    after = "|".join(re.escape(t) for t in col.tokens)
                    pattern = (rf"(?:(?<= )(?:{after})s? {form}(?= )(?! (?:difference|relationship|trend|link|change))|"
                               rf"(?<= ){form}(?= (?:and|vs|versus|or) [a-z0-9] )|(?<= [a-z0-9] and ){form}(?= )|"
                               rf"(?<= [a-z0-9] vs ){form}(?= )|(?<= [a-z0-9] or ){form}(?= )|(?<= [a-z0-9] versus ){form}(?= ))")
                for m in re.finditer(pattern, text):
                    found.append((m.start(), m.end(), name, v))
    found.sort(key=lambda f: (-(f[1] - f[0]), f[0]))
    taken: list[tuple[int, int, str]] = []
    out: dict[str, list[str]] = {}
    for start, end, name, v in sorted(found, key=lambda f: (-(f[1] - f[0]), f[2] not in named, f[0])):
        if any(not (end <= a or start >= b) and (owner != name or (a, b) != (start, end)) for a, b, owner in taken):
            continue
        taken.append((start, end, name))
        if v not in out.setdefault(name, []):
            out[name].append(v)
    return out


def _sex_levels(col) -> dict[str, str]:
    """{level: "male"/"female"} for a two-level column recording sex, however its levels are written."""
    read = {v: {"m": "male", "male": "male", "f": "female", "female": "female"}.get(v.strip().lower()) for v in col.values}
    if len(read) == 2 and set(read.values()) == {"male", "female"} and set(col.tokens) & {"sex", "gender"}:
        return read
    return {}


def _one_edit(a: str, b: str) -> bool:
    """One letter added, dropped, changed, or two neighbours swapped."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    if len(a) == len(b):
        return a[i + 1:] == b[i + 1:] or (a[i:i + 2] == b[i:i + 2][::-1] and a[i + 2:] == b[i + 2:])
    short, long = sorted((a, b), key=len)
    return short[i:] == long[i + 1:]


def respell(question: str, catalog: Catalog) -> tuple[str, list[str]]:
    """(the question with likely misspellings of column words corrected, what was changed). A word is corrected only
    when it matches no column as written, is one edit from exactly one column word, and is not a word the planner
    itself reads. Every correction is reported."""
    words = {t for c in catalog.columns.values() for t in c.tokens if len(t) >= 5 and t.isalpha()}
    notes: list[str] = []

    values = " ".join(str(v).lower() for c in catalog.columns.values() for v in c.values)

    def fix(m: re.Match) -> str:
        w = m.group(0)
        low = w.lower()
        stem = _words(low)[0] if _words(low) else low
        if len(low) < 5 or low in SUBJECTS or re.search(rf"\b{low}\b", values) or any(_same(stem, t) or _synonym(stem, t) for c in catalog.columns.values()
                                                  for t in c.tokens):
            return w
        if _LOW.search(low) or _HIGH.search(low) or any(rx.search(low) for rx in _RX.values()):
            return w
        near = sorted({t for t in words if t[0] == low[0] and (_one_edit(low, t) or _one_edit(stem, t))})
        if len(near) != 1:
            return w
        notes.append(f"'{w}' is read as '{near[0]}'.")
        return near[0]

    return re.sub(r"[A-Za-z]+", fix, question), notes


def question_parts(question: str, catalog: Catalog) -> list[str]:
    """The separate questions in one entry, when each names columns of its own."""
    question = re.sub(r"\s*\(use [^)]+\)", "", question)          # a chosen column is not a second question
    parts = [p.strip(" ?.,;") for p in re.split(r"\?\s+|;\s+|\s*,?\s+and\s+(?:also\s+)?(?=(?:does|do|did|is|are|which|why|what|how)\b)",
                                                question, flags=re.IGNORECASE) if p.strip(" ?.,;")]
    if len(parts) < 2 or any(len(p.split()) < 3 or not column_hits(p, catalog)[0] for p in parts):
        return []
    return [p[0].upper() + p[1:] + "?" for p in parts]


def _binary_levels(question: str, catalog: Catalog, name: str) -> list[str] | None:
    """"completed test preparation" / "did not complete test preparation" -> the levels of a yes/no-like column."""
    col = catalog.col(name)
    if len(col.values) != 2 or not col.positive:
        return None
    negative = next(v for v in col.values if v != col.positive)
    text = _norm_text(question)
    words = [t for t in col.tokens if t not in GENERIC_TOKENS and len(t) > 2]
    if not words:
        return None
    near = "|".join(re.escape(w[:5]) for w in words)
    neg_word = r"(?:not|didnt|did not|without|no|never|havent|have not|non)"
    negated = re.search(rf"\b{neg_word}\b (?:\w+ ){{0,3}}?(?:{near})", text) or \
        re.search(r"(?:those|students|people|customers|ones) who (?:did not|didnt|have not|havent|do not|dont)\b", text) or \
        re.search(r"\b(?:with|and|vs|versus) (?:those )?(?:who )?(?:did not|didnt|not)\b", text)
    affirmed = re.search(rf"(?:\b(?:completed?|completing|took|taking|take|with|has|have|having|did)\b (?:\w+ ){{0,2}}?(?:{near}))", text)
    if affirmed and re.search(rf"\b(?:not|didnt|without|never) (?:\w+ ){{0,2}}?(?:completed?|completing|took|take|taking|have|had) "
                              rf"(?:\w+ ){{0,2}}?(?:{near})", text) and not re.search(r"who (?:did not|didnt)", text):
        affirmed = None
    # "defaulters and non-defaulters": the word stands on its own as well as negated, so both groups are named
    named_both = negated and len(re.findall(rf"(?:{near})", text)) >= 2 \
        and re.search(r"\b(?:and|vs|versus|or|between)\b", text)
    if affirmed and negated or named_both:
        return [col.positive, negative]
    if negated:
        return [negative]
    if affirmed and re.search(rf"\b(?:completed?|took|taking)\b", text):
        return [col.positive]
    return None


# ------------------------------------------------------------------ targets --

def column_target(catalog: Catalog, df: pd.DataFrame, name: str, aggregation: str | None = None) -> dict:
    col = catalog.col(name)
    if col.kind in ("category", "boolean") and (col.kind == "category" or col.minimum is None):
        level = col.positive or (col.values[-1] if col.values else None)
        if len(col.values) == 2:
            return {"kind": "rate", "columns": [name], "level": level, "agg": "rate",
                    "label": f"share of records with {label(name)} = {level}"}
        return {"kind": "category", "columns": [name], "agg": "share", "label": label(name)}
    agg = aggregation or "mean"
    return {"kind": "column", "columns": [name], "agg": agg, "label": label(name), "additive": col.additive}


def composite_target(catalog: Catalog, family: str, columns: list[str]) -> dict:
    return {"kind": "composite", "columns": list(columns), "agg": "mean", "additive": False,
            "label": f"average {family} across " + ", ".join(label(c) for c in columns)}


def ratio_target(r: dict) -> dict:
    return {"kind": "ratio", "columns": r["columns"], "agg": "ratio", "label": r["name"], "numerator": r["numerator"],
            "denominator": r["denominator"], "percent": r["percent"], "additive": False}


def _asked_aggregation(question: str) -> str | None:
    q = question.lower()
    for word, agg in ((r"\bmedian\b", "median"), (r"\b(?:total|sum)\b", "sum"), (r"\b(?:average|mean)\b", "mean"),
                      (r"\b(?:maximum|max)\b", "max"), (r"\b(?:minimum|min)\b", "min"),
                      (r"\b(?:how many|count|number of)\b", "count")):
        if re.search(word, q):
            return agg
    return None


def _options(templates: list[tuple[str, str]]) -> list[dict]:
    return [{"label": a, "question": b} for a, b in templates][:6]


def _measure_candidates(catalog: Catalog) -> list[str]:
    return [m for m in catalog.measures if catalog.col(m).kind == "numeric"] or catalog.measures


def _date_column(question: str, catalog: Catalog, hits: list[Hit], plan: Plan) -> str | None:
    if not catalog.dates:
        return None
    named = [h.column for h in hits if h.column in catalog.dates]
    if named:
        return named[0]
    if len(catalog.dates) == 1:
        return catalog.dates[0]
    preferred = sorted(catalog.dates, key=lambda d: (not set(catalog.col(d).tokens) & {"order", "transaction", "sale", "invoice",
                                                                                        "event", "activity", "date"},
                                                     bool(set(catalog.col(d).tokens) & {"birth", "created", "updated", "end"}),
                                                     catalog.col(d).missing))
    chosen = preferred[0]
    plan.assumptions.append(f"The dataset has {len(catalog.dates)} date columns; '{chosen}' is used. Name another "
                            f"({', '.join(d for d in catalog.dates if d != chosen)}) to use it instead.")
    return chosen


_BUCKET = re.compile(
    r"\b(?P<form>by|per|for each|in each|each|every|which)\s+(?:calendar\s+)?(?P<unit>day|week|month|quarter|year)s?\b"
    r"(?!\s+(?:of|in)\s+(?!(?:19|20)\d\d\b))|\b(?P<every>daily|weekly|monthly|quarterly|yearly|annually)\b|"
    r"\b(?P<span>day|week|month|quarter|year)[- ]by[- ](?P=span)\b", re.IGNORECASE)
_GRAINS = {"day": "D", "dai": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y", "annual": "Y"}


def time_bucket(question: str, catalog: Catalog) -> tuple[str, str, str] | None:
    """(grain, the unit, the words used) for a question that lists by a calendar period ("revenue by month", "weekly
    orders", "which quarter"). None when a column of the dataset is named for that period, which is then what is meant."""
    m = _BUCKET.search(_without_column_names(question, catalog))
    if not m:
        return None
    unit = m.group("unit") or m.group("span") or re.sub(r"(?:ly|ally)$", "", m.group("every").lower())
    unit = {"dai": "day", "annu": "year", "annual": "year"}.get(unit.lower(), unit.lower())
    if any(unit in c.tokens for c in catalog.columns.values() if c.kind != "datetime"):
        return None
    return _GRAINS[unit], unit, (m.group("form") or "").lower()


def is_temporal(question: str, catalog: Catalog | None = None) -> bool:
    """Whether the question is about movement over time: a period, a trend or a season is named, or something is
    said to have changed. "Does X increase Y" asks about an effect, not about time. With a catalogue, a column the
    question groups by is not read as naming time."""
    if catalog is not None and question:
        question = _without_grouping_names(question, catalog)
    is_ = {k: bool(_RX[k].search(question or "")) for k in ("period", "season", "trend", "changepoint", "change", "effect",
                                                            "relationship", "controlled")}
    is_["period"] = is_["period"] or investigator.names_periods(question or "")
    return (is_["period"] or is_["season"] or is_["trend"] or is_["changepoint"]
            or (is_["change"] and not is_["effect"] and not is_["relationship"] and not is_["controlled"]))


# --------------------------------------------------------------------- plan --

_MARKET_WORDS = ((r"\b(?:maximum |max |largest |biggest |deepest |worst )?draw ?downs?\b|\bpeak[- ]to[- ]trough\b",
                  derived.DRAWDOWN),
                 (r"\b(?:(?:average|mean|total|typical) )?(?:(?:daily|price) )?returns?\b|\breturned\b", derived.RETURN))


def _price_plan(question: str, df: pd.DataFrame, catalog: Catalog, parent: dict | None) -> Plan | None:
    """A question about returns, volatility or drawdown of a price history. Rankings and single figures are answered
    per asset from the prices; any other question reads the return or drawdown as a column worked out per record."""
    carried = (parent or {}).get("calculated") or {}
    what = derived.asks(question)
    previous_market = ((parent or {}).get("target") or {}).get("kind") == "market"
    if what is None and not (carried.get("derive") or previous_market):
        return None
    found = derived.market(df, catalog)
    if found is None:
        return None
    asked = what or (parent["target"].get("measure") if previous_market else
                     "drawdown" if carried.get("derive") == "drawdown" else "return")
    calculated = derived.calculation(found, "drawdown" if asked == "drawdown" else "return")
    worded = question
    for pattern, column in _MARKET_WORDS:
        worded = re.sub(pattern, column, worded, flags=re.IGNORECASE)
    worded = re.sub(r"\bvolatil\w*|\brisk(?:y|ier|iest)?\b", derived.RETURN, worded, flags=re.IGNORECASE)
    widened = calc.with_calculated(df, calculated)
    seen = cat.understand(widened)
    plan = _read_plan(worded, widened, seen, parent)
    plan.question = question.strip()
    summary = what is not None or previous_market
    temporal = is_temporal(question, catalog) and what != "drawdown"
    if summary and not temporal and (plan.intent in ("rank", "compare", "aggregate", "contribution", "segments", "driver", "")
                                     or plan.clarification) \
            and not re.search(r"\bwhy\b|\bfactors?\b|\bassociated\b|\brelat|\boutlier|\bunusual|\bdistribut", question, re.I):
        hits, _ = column_hits(worded, seen)
        values = value_hits(question, catalog, {h.column for h in hits})
        filters = [{"column": n, "op": "==", "value": v[0]} if len(v) == 1 else {"column": n, "op": "in", "value": v}
                   for n, v in values.items()]
        if asked == "return" and re.search(r"\b(?:average|mean|typical)\b|\bdaily returns?\b", question, re.I):
            asked = "mean"
        one = found.asset is not None and len(values.get(found.asset, [])) == 1
        low = re.search(r"\b(?:least|lowest|smallest|shallowest|safest|calmest)\b" if asked not in ("return", "mean") else
                        r"\b(?:least|lowest|smallest|worst|poorest|weakest)\b", question, re.I)
        plan = Plan(question=question.strip(), intent="rank" if found.asset and not one else "aggregate",
                    target={"kind": "market", "measure": asked, "columns": [found.price],
                            "label": {"return": "total return", "mean": f"average {derived.RETURN}",
                                      "volatility": "volatility of returns",
                                      "drawdown": "largest drawdown"}[asked] + f" of {label(found.price)}"},
                    factor=None if one else found.asset, filters=filters, direction="low" if low else "high")
    plan.calculated = calculated
    plan.assumptions += [n for n in calculated["notes"] if n not in plan.assumptions]
    return plan


_ENTITY_WORDS = {"customer", "client", "buyer", "shopper", "consumer", "user", "member", "account", "guest"}
_NOT_AN_ENTITY = {"segment", "type", "group", "category", "tier", "region", "country", "city", "status", "class", "level", "count",
                  "satisfaction", "age", "gender", "since", "rating", "score"}
_ENTITY_MONEY = re.compile(r"\b(?:revenue|revenues|spend|spends|spending|spent|sales|sale|value|worth|contribut\w*|generat\w*|"
                           r"purchas\w*|pays?|paid|buys?|bought|earn\w*)\b", re.I)
_ENTITY_NOT = re.compile(r"\b(?:per|each|every|by|for each)\s+(?:order|transaction|record|row|invoice|item|product|visit|basket|sale)s?\b|"
                         r"\bhow many\b|\bnumber of\b|\bcount\b|\bwhy\b|\bforecast|\bpredict", re.I)
_ENTITY_AVERAGE = re.compile(r"\baverage|\bmean\b|\btypical|\bmedian\b|\bper\s+customer\b|\bcustomer value\b", re.I)
_ENTITY_PERIOD = re.compile(r"\bper\s+(?:customer\s+)?(?:per\s+)?(month|week|quarter|year|day)\b|\b(monthly|weekly|quarterly|yearly|daily)\b", re.I)


def _entity_plan(question: str, df: pd.DataFrame, catalog: Catalog) -> Plan | None:
    """Revenue per customer: each customer's records added up. Without this a question about customers is answered per
    record (a customer with many small orders counts many times). Only when the question names the repeating column that
    identifies who a record belongs to, asks about money, and names no other grouping."""
    if not _ENTITY_MONEY.search(question) or _ENTITY_NOT.search(question) or calc.asks_order_value(question):
        return None
    words = set(cat.tokens(question))
    candidates = [n for n, c in catalog.columns.items()
                  if c.kind in ("identifier", "text", "category") and set(c.tokens) & _ENTITY_WORDS and not set(c.tokens) & _NOT_AN_ENTITY
                  and set(c.tokens) & words and 3 <= c.unique < 0.95 * max(1, catalog.rows - c.missing)]
    if not candidates:
        return None
    who = candidates[0]
    hits, _ = column_hits(question, catalog)
    if any(h.column in catalog.dimensions and h.column != who for h in hits):
        return None
    period = _ENTITY_PERIOD.search(question)
    if is_temporal(question, catalog) and not period:
        return None
    low = re.search(r"\b(?:least|lowest|smallest|worst|fewest)\b", question, re.I)
    average = bool(_ENTITY_AVERAGE.search(question)) and not re.search(r"\b(?:most|highest|top|largest|biggest|best|which|who|compare|contribut\w*|each|every)\b", question, re.I)
    listed = re.search(r"\bhow much (?:does|do|did|has|have) (?:each|every|the) \w+ (?:spend|spent|pay|paid|generate|bring)\b|"
                       r"\bcompare \w+(?:'s)? (?:spend\w*|revenue|sales|value)\b|\b\w+ spending\b", question, re.I)
    if not average and not listed:        # "which customers bring in the most revenue" is a contribution question: its own route
        return None
    plan = Plan(question=question.strip(), intent="aggregate", direction="low" if low else "high", time_column=None,
                target={"kind": "entity", "columns": [who], "label": f"revenue per {label(who)}", "mode": "average" if average else "rank",
                        "period": (period.group(1) or {"monthly": "month", "weekly": "week", "quarterly": "quarter", "yearly": "year",
                                                         "daily": "day"}[period.group(2).lower()]).lower() if period else None})
    plan.assumptions.append(f"Revenue per {label(who)} is the total revenue of all records of one {label(who)}; it is not the average per record.")
    return plan



def _budget_plan(question: str, catalog: Catalog) -> Plan | None:
    """Actual against budget, in total or by group."""
    if not derived.asks_variance(question) or is_temporal(question, catalog):
        return None
    found = derived.budget_columns(catalog)
    if found is None:
        return None
    hits, _ = column_hits(question, catalog)
    dims = [h.column for h in hits if h.column in catalog.dimensions] or catalog.dimensions[:1]
    low = re.search(r"\b(?:under|below|underspen\w*|least|lowest|smallest)\b", question, re.I)
    plan = Plan(question=question.strip(), intent="rank" if dims else "aggregate", factor=dims[0] if dims else None,
                direction="low" if low else "high",
                target={"kind": "variance", "columns": [found.actual, found.budget],
                        "label": f"budget variance ({label(found.actual)} minus {label(found.budget)})"})
    plan.assumptions.append(f"Budget variance is the total of '{found.actual}' minus the total of '{found.budget}'; above "
                            "zero is over budget.")
    return plan


def make_plan(question: str, df: pd.DataFrame, catalog: Catalog | None = None, parent: dict | None = None,
              metrics: list[dict] | None = None) -> Plan:
    """How a question is read against this dataset. A question about revenue (or the value of an order), of a dataset
    that records none but has a quantity and a unit price or an approved definition, is read with revenue calculated
    record by record -- except a change between periods, which is decomposed from the same formula by the temporal
    engines. `metrics` are the team's approved definitions the question names."""
    question = (question or "").strip()
    if question and len(df) >= 3:
        catalog = catalog or cat.understand(df)
        special = (_price_plan(question, df, catalog, parent) or _budget_plan(question, catalog)
                   or (None if parent else _entity_plan(question, df, catalog)))
        if special is not None:
            return special
    carried = (parent or {}).get("calculated")
    if carried and (carried.get("derive") or not set(carried["inputs"]) <= set(df.columns)):
        carried = None
    calculated, note = carried, ""
    if calculated is None and (revenue.asks_revenue(question) or calc.asks_order_value(question)):
        calculated, note = calc.calculation(df, metrics)
    if calculated:
        widened = calc.with_calculated(df, calculated)
        seen = cat.understand(widened)
        calc.over_orders(seen, calculated)
        plan = _read_plan(question, widened, seen, parent)
        target = plan.target or {}
        used = target.get("columns", []) + (plan.other or {}).get("columns", []) + [plan.factor]
        if plan.intent != "temporal_change" and (calculated["column"] in used or target.get("numerator") == calculated["formula"]
                                                 or not plan.ok):
            plan.calculated = calculated
            for extra in calculated.get("filters") or []:
                if extra not in plan.filters:
                    plan.filters = [*plan.filters, extra]
            plan.assumptions += [n for n in [*calculated["notes"], note] if n and n not in plan.assumptions]
            return plan
    if carried:
        parent = calc.for_other_engines(parent, carried)
    plan = _read_plan(question, df, catalog, parent)
    if note and plan.intent != "temporal_change" and note not in plan.assumptions:
        plan.assumptions.append(note)
    return plan


_COUNTS_VALUES = re.compile(r"\b(?:how many|count|number of|unique|distinct|different)\b", re.IGNORECASE)


def _named_constant(question: str, catalog: Catalog, df: pd.DataFrame) -> str | None:
    """The answer for a question that names a column holding one value in every record (and is not counting its values):
    nothing varies, so nothing can be averaged across, compared or explained by it."""
    if _COUNTS_VALUES.search(question):
        return None
    for name in catalog.constants:
        spelled = r"[\s_\-]+".join(re.escape(t) for t in (cat.tokens(name) or [name]))
        if not re.search(rf"(?<![A-Za-z0-9]){spelled}(?![A-Za-z0-9])", question, re.IGNORECASE):
            continue
        present = df[name].dropna()
        value = present.iloc[0] if len(present) else None
        shown = "no value at all" if value is None else f"the single value {value!r}" if isinstance(value, str) else f"the single value {value:g}" \
            if isinstance(value, (int, float, np.integer, np.floating)) else f"the single value {value}"
        return (f"'{name}' holds {shown} in every record, so it does not vary: it cannot differ between groups, change over "
                "time, or help explain any other column, and any average of it is just that value.")
    return None


_PER_QUANTITY = re.compile(r"\b([a-z][a-z_ ]*?)\s+per\s+(?:each\s+|one\s+)?([a-z]+)\b", re.IGNORECASE)
_QUANTITY_NOUNS = {"unit", "item", "piece", "quantity", "qty", "pack", "kg", "ton", "tonne", "litre", "liter", "hectare", "acre",
                   "hour", "visit", "session", "seat", "room", "night", "passenger", "mile", "kilometre", "km"}


def _per_quantity(question: str, catalog: Catalog, hits: list[Hit]) -> dict | None:
    """"What is sales per unit?", "cost per hectare": an amount divided by the quantity column it is per -- both added up
    first, then divided (a ratio of totals, not an average of per-record ratios). Needs the amount and the quantity to
    be two different numeric columns of the data."""
    found = _PER_QUANTITY.search(question)
    if not found:
        return None
    noun = (cat.tokens(found.group(2)) or [""])[0]
    if noun not in _QUANTITY_NOUNS:
        return None
    bottoms = [h.column for h in hits if h.column in catalog.measures and noun in catalog.col(h.column).tokens
               and catalog.col(h.column).kind == "numeric" and catalog.col(h.column).scale != column_scale.CODE]
    if len(bottoms) != 1:
        return None
    before = len(_words(question[:found.start(2)]))
    tops = [h.column for h in hits if h.column != bottoms[0] and h.column in catalog.measures
            and catalog.col(h.column).kind == "numeric" and catalog.col(h.column).scale != column_scale.CODE
            and h.first < before]
    if len(tops) != 1:
        return None
    top, bottom = tops[0], bottoms[0]
    return {"name": f"{label(top)} per {noun}", "words": [], "numerator": f'sum("{top}")', "denominator": f'sum("{bottom}")',
            "columns": [top, bottom], "percent": False, "per_quantity": True}


def _read_plan(question: str, df: pd.DataFrame, catalog: Catalog | None = None, parent: dict | None = None) -> Plan:
    catalog = catalog or cat.understand(df)
    question = (question or "").strip()
    plan = Plan(question=question)
    if not question:
        plan.unanswerable = "The question is empty."
        return plan
    if not len(df) or not len(df.columns):
        plan.unanswerable = "The dataset has no rows, so there is nothing to investigate."
        return plan
    previous = Plan.from_dict(parent) if parent and parent.get("question") else None
    if previous:
        used = (previous.target or {}).get("columns", []) + (previous.other or {}).get("columns", []) \
            + [previous.factor, previous.stratify] + [f["column"] for f in previous.filters]
        gone = sorted({c for c in used if c and c != "*" and c not in df.columns})
        if gone:
            plan.assumptions.append(f"The question before used {', '.join(gone)}, which this version of the dataset no "
                                    "longer has, so nothing is carried over from it.")
            previous = None
    parts = question_parts(question, catalog)
    if parts:
        plan.clarification = {"reason": f"This asks {len(parts)} separate questions. Investigate one at a time, starting "
                                        "with either of these.", "options": _options([(p, p) for p in parts])}
        return plan
    question, corrections = respell(question, catalog)
    plan.assumptions += corrections
    question, readings_made = vocabulary.phrases(question, catalog, (catalog.domain or {}).get("domain"))
    plan.assumptions += readings_made
    flat = _named_constant(question, catalog, df)
    if flat:
        plan.unanswerable = flat
        return plan
    is_ = {k: bool(rx.search(question)) for k, rx in _RX.items()}
    bare = _without_column_names(question, catalog)
    for k in ("forecast", "period", "driver", "factor_words"):
        is_[k] = bool(_RX[k].search(bare))
    is_["period"] = is_["period"] or investigator.names_periods(bare)
    ungrouped = _without_grouping_names(bare, catalog)
    for k in ("season", "trend"):
        is_[k] = bool(_RX[k].search(ungrouped))
    hits, ambiguous = column_hits(question, catalog)
    plan.assumptions += [h.note for h in hits if h.note]
    alike = lambda w, t: _same(w, t) or _synonym(w, t)
    for column, at, word in readings.outcome_words(question, catalog, {i for h in hits for i in h.at}, alike):
        if column not in {h.column for h in hits}:
            hits.append(Hit(column, at, 1.0, 1))
            plan.assumptions.append(f"“{word}” is read as the column '{column}'.")
    entity = readings.entity_group(question, catalog)
    if entity and entity[0] not in {h.column for h in hits}:
        position = next((i for i, w in enumerate(_words(question)) if w == entity[1]), 0)
        hits.append(Hit(entity[0], [position], 1.0, 1))
        plan.assumptions.append(f"“{entity[1]}s” are read from the identifying column '{entity[0]}'.")
    hits.sort(key=lambda h: h.first)
    named = {h.column for h in hits}
    values = value_hits(question, catalog, named)
    for name in list(named):
        if name in catalog.dimensions:
            binary = _binary_levels(question, catalog, name)
            if binary:
                values[name] = binary
    if previous and previous.factor and previous.factor in catalog.columns:
        binary = _binary_levels(question, catalog, previous.factor)
        if binary and previous.factor in named:
            values[previous.factor] = binary
    plan.claims_cause = is_["causal"]
    low, high = _LOW.search(question), _HIGH.search(question)
    plan.direction = "low" if low and (not high or low.start() <= high.start()) else "high" if high else None
    if plan.direction is None and previous and previous.intent in ("rank", "segments", "contribution"):
        plan.direction = previous.direction          # "and for girls only?" still asks for the same end of the ranking
    plan.aggregation = _asked_aggregation(question)
    plan.candidates = "categorical" if re.search(r"categorical (?:variable|factor|column|attribute|feature)", question, re.I) else \
        "numeric" if re.search(r"numeric(?:al)? (?:variable|factor|column|attribute|feature)", question, re.I) else None

    if is_["forecast"] and not is_["season"]:
        plan.unanswerable = ("This page explains the data that was recorded; it does not forecast. Ask the forecasting "
                             "question on the Ask a question page, or use What-if for scenarios.")
        return plan

    grouped_numbers = readings.numbers_as_groups(question, catalog, hits)
    groupable = [*catalog.dimensions, *grouped_numbers, *([entity[0]] if entity else [])]
    measures = [h for h in hits if h.column in catalog.measures and catalog.col(h.column).kind in ("numeric",)
                and h.column not in grouped_numbers]
    categories = [h for h in hits if h.column in groupable]
    outcome_flags = [h for h in categories if set(catalog.col(h.column).tokens) & semantics._OUTCOME_WORDS
                     and catalog.col(h.column).kind in ("boolean", "category")]
    q_words = set(_words(question))

    # ------------------------------------------------- counting and unknowns --
    wanted = readings.counted(question, catalog, {t for m in catalog.measures for t in catalog.col(m).tokens}, alike)
    if wanted and not is_temporal(question, catalog) \
            and not (previous is None and re.search(r"\bwhy\b|\bfactors?\b|associated|relat|affect", question, re.I)):
        counting = _counting(plan, question, catalog, wanted, hits, values, groupable)
        if counting is not None:
            return counting
    unseen = readings.unrecorded(question, catalog, alike) if previous is None else None
    if unseen:
        said, how = unseen
        outcome = next((h.column for h in reversed(hits) if h.column in catalog.measures + catalog.dimensions), None)
        if how == "effect":
            plan.unanswerable = f"No column in this dataset records {said}, so its effect cannot be measured."
            if outcome:
                plan.clarification = {"reason": plan.unanswerable + " This can be answered instead:", "options": _options(
                    [(f"Factors associated with {label(outcome)}", f"Which factors are associated with {outcome}?")])}
        else:
            others = [d for d in catalog.dimensions if d not in (outcome,)][:5]
            plan.unanswerable = f"No column in this dataset records {said}."
            if others:
                plan.clarification = {
                    "reason": plan.unanswerable + f" Which grouping should be used instead? Name one of: {', '.join(others)}.",
                    "options": _options([(f"By {label(d)}", re.sub(rf"\b{re.escape(said)}\b", d, plan.question, flags=re.I))
                                         for d in others])}
        return plan
    cut = readings.threshold(question, catalog, hits)
    mark = None if cut else readings.pass_choices(question, catalog, series_columns(catalog))
    if mark:
        plan.intent, plan.clarification = "aggregate", mark
        return plan

    ratio = next((r for r in catalog.ratios if any(re.search(rf"\b{w}", question, re.I) for w in r["words"])), None)
    ratio = ratio if ratio and not any(set(catalog.col(h.column).tokens) & {"margin"} for h in measures) else None

    if ratio is None:
        ratio = _per_quantity(question, catalog, hits)

    if ratio is None and calc.asks_order_value(question) \
            and not any({"order", "basket", "invoice"} & set(catalog.col(h.column).tokens) and h.column in catalog.measures
                        for h in hits):
        ratio, asked = _order_value(plan, df, catalog)
        if asked:
            return plan

    # ------------------------------------------------------------ the intent --
    temporal = is_temporal(question, catalog)
    intent = ""
    if is_["quality"]:
        intent = "quality"
    elif is_["cohort"] and not (temporal and not catalog.identifiers and measures):
        intent = "cohort"
    elif re.search(r"\bchurn(?:ed)?\b|\battrition\b", question, re.I) and catalog.dates and catalog.identifiers \
            and not any(set(c.tokens) & {"churn", "churned", "attrition", "left", "leaver", "retained"} for c in catalog.columns.values()):
        intent = "cohort"           # no column says who churned: it is read from who stopped coming back
    elif is_["funnel"]:
        intent = "funnel"
    elif temporal:
        why = bool(re.search(r"\bwhy\b|what (?:caused|drove|explains|led)|contribut|which .{0,40}(?:most|driv)", question, re.I))
        if is_["season"]:
            intent = "seasonality"
        elif is_["changepoint"]:
            intent = "change_point"
        elif is_["trend"] and not why:
            intent = "trend"
        else:
            intent = "temporal_change"
    elif is_["controlled"]:
        intent = "controlled"
    elif is_["relationship"] and is_["interaction"]:
        intent = "relationship"
    elif is_["interaction"]:
        intent = "interaction"
    elif is_["anomaly"] and is_["distribution"]:
        intent = "distribution"
    elif is_["anomaly"]:
        intent = "anomaly"
    elif is_["distribution"] and not (is_["driver"] and re.search(r"\bwhy\b", question, re.I) and categories):
        intent = "distribution"
    elif is_["relationship"] and len(measures) + len(categories) >= 2:
        intent = "relationship"
    elif len(measures) + len(categories) >= 2 and not is_["factor_words"] and not re.search(r"\bwhy\b", question, re.I) \
            and re.match(r"\s*(?:do|does|did|is|are)\b", question, re.I) \
            and re.search(r"\b(?:more|higher|fewer|less|lower|longer|older|younger|larger|bigger|greater)\b.*\b\w+\s+"
                          r"(?:more|higher|lower|less|longer|shorter|better|worse|fewer|older|larger|bigger)\s*\?*\s*$|"
                          r"\b(?:longer|shorter)\s+[a-z_]+\s*\?*\s*$", question, re.I):
        intent = "relationship"          # "do patients with more X stay longer?": the pair is asked about, neither is the outcome
    elif len(measures) >= 2 and is_["compare"] and not categories and not values and \
            re.search(r"\bbetween\b.*\band\b|\bversus\b|\bvs\b|\bthan\b|compare|differ\w* from", question, re.I):
        intent = "paired"
    elif is_["contribution"]:
        intent = "contribution"
    elif len(measures) + len(categories) >= 2 and not is_["factor_words"] \
            and (categories or re.match(r"\s*(?:is|are|does|do)\b", question, re.I)) \
            and re.search(r"associated with|related to", question, re.I) and not re.search(r"\bwhy\b", question, re.I):
        intent = "relationship"          # two named columns: the question is about that pair, not about every factor
    elif is_["factor_words"] or re.search(r"associated with|what explains|related to", question, re.I):
        intent = "driver"
    elif is_["segments"] and not (re.search(r"\bwhy\b", question, re.I) and measures):
        intent = "segments"
    elif is_["rank"]:
        intent = "rank"
    elif is_["significance"]:
        intent = "compare"
    elif re.search(r"\bwhy\b|\bexplain|\breason", bare, re.I):
        intent = "driver"
    elif is_["aggregate"] and not is_["compare"]:
        intent = "aggregate"
    elif is_["compare"] or is_["effect"]:
        intent = "compare"
    elif is_["driver"]:
        intent = "driver"
    elif is_["relationship"]:
        intent = "driver"
    elif values or categories and measures:
        intent = "compare"

    # a follow-up that only names a new column, value or filter keeps the kind of question being asked
    elliptical = bool(re.match(r"\s*(?:now|and|also|then|ok|okay|what about|how about|same for|only|just|for|among|within|by|"
                               r"break|split|show|compare)\b", question, re.I))
    if previous and (not intent or (elliptical and intent in ("compare", "aggregate", "") and previous.intent in (
            "compare", "rank", "driver", "controlled", "distribution", "anomaly", "contribution", "relationship"))):
        if not intent or _NARROWS.match(question) \
                or (_SAME_GROUPS.search(question) and intent == ""):
            intent = previous.intent
    if previous and not intent:
        intent = previous.intent
    # "what about the West?" after a question about change over time is still about that change
    if previous and elliptical and not temporal and previous.engine in ("temporal", "series") \
            and intent in ("compare", "aggregate", "driver", "rank"):
        intent = previous.intent if not re.search(r"\bwhich\b|\bfactors?\b|associated", question, re.I) else intent
    # "what about study time?" after "what is associated with the final grade?" asks about study time as one of those
    # factors; a sibling outcome ("what about reading?") instead takes the outcome's place
    if previous and previous.intent == "driver" and intent == "driver" and previous.target and len(measures) == 1 \
            and not categories and not values and re.match(r"\s*(?:and )?(?:what|how) about\b", question, re.I) \
            and previous.target.get("kind") == "column":
        new, old = measures[0].column, previous.target["columns"][0]
        if new != old and not any({new, old} <= set(f) for f in
                                  list(catalog.families.values()) + numbered_series(catalog)):
            intent = "relationship"
            plan.assumptions.append(f"'{new}' is read as a factor of {old}, the outcome of the question before. To ask what "
                                    f"is associated with {new} instead, ask exactly that.")
    absent = next((CONCEPTS_NEEDING_A_COLUMN[w] for w in _words(question) if w in CONCEPTS_NEEDING_A_COLUMN
                   and not any(_same(w, t) or _synonym(w, t) for c in catalog.columns.values() for t in c.tokens)
                   and not (ratio and w == "margin")), None)
    # "why?" and the like name nothing: guessing a column would answer a question nobody asked
    vague = not hits and not ambiguous and not values and previous is None and len(_words(question)) <= 4 \
        and intent in ("driver", "compare", "") and ratio is None \
        and not (intent == "compare" and (_GROUPS_ASKED.search(question) or _COMPARE_WHO.search(question)))
    if vague and not absent and not re.search(r"perform|scor|grade|\bmarks?\b|result|achiev|attainment|\boutcomes?\b",
                                              question, re.I) \
            and not (_FARING.search(question) and _EDUCATION.search(question)) \
            and not (intent and named_in_part(question, catalog)[0]):
        intent = ""
    if not intent and not absent and _FARING.search(question) and _EDUCATION.search(question) \
            and (series_columns(catalog) or catalog.families):
        intent = "driver"          # "which students do better?": what goes with a better result, once the result is chosen
    if not intent and absent:
        have = _measure_candidates(catalog)
        plan.unanswerable = (f"No column in this dataset records {absent}, so this question cannot be answered from it."
                             + (f" Numeric columns available: {', '.join(have[:8])}." if have else ""))
        return plan
    if not intent:
        if measures or categories or outcome_flags:
            intent = "driver" if measures or outcome_flags else "compare"
        else:
            plan.clarification = {
                "reason": "I could not tell what to investigate. Name a column, or pick one of these.",
                "options": _options([(q, q) for q in catalog.examples])}
            return plan
    # "how do outcomes differ between groups?" names no factor whose effect could depend on another: it asks which groupings
    # go with a difference
    if intent == "interaction" and previous is None and not categories and _ANY_GROUPS.search(question) \
            and not re.search(r"interact|depends? on|moderat", question, re.I):
        intent = "driver"
    # "how do students compare?" names no grouping either: every one the dataset has is looked at
    if intent == "compare" and previous is None and not categories and not values and not outcome_flags \
            and _EDUCATION.search(question) and _FARING.search(question) and len(measures) <= 1 \
            and (series_columns(catalog) or catalog.families):
        intent = "driver"
    # "revenue by month", "which week sold most": the figure for each period of the dataset's calendar
    bucket = time_bucket(question, catalog)
    cycle = re.search(r"\b(?:by|per|each|which)\s+(?:(day) of (?:the )?week|(week ?day)|(month) of (?:the )?year)\b", bare, re.I)
    if cycle and catalog.dates and not is_["period"] \
            and not any({"day", "week", "weekday", "month"} & set(c.tokens) for c in catalog.columns.values() if c.kind != "datetime"):
        bucket, intent = (("M", "month", "by") if cycle.group(3) else ("D", "day", "by")), "seasonality"
    if bucket and not is_["period"] and intent not in ("quality", "cohort", "funnel", "temporal_change", "relationship",
                                                      "controlled", "interaction", "paired", "anomaly", "distribution"):
        listed = intent not in ("seasonality", "change_point") and not is_["factor_words"] \
            and not re.search(r"\bwhy\b|\baffect|\bdriv|\bexplain|associated|influenc", question, re.I)
        if catalog.dates and (listed or intent in ("seasonality", "change_point", "trend")):
            plan.grain = bucket[0]
            if listed:
                plan.listing = not is_["trend"]
                intent = "trend"
        elif listed and not catalog.dates and bucket[2] in ("by", "for each", "in each", "which"):
            plan.intent = "trend"
            plan.unanswerable = (f"This dataset has no date column and no column named for the {bucket[1]}, so figures "
                                 f"cannot be listed by {bucket[1]}.")
            return plan
    plan.intent = intent

    # ------------------------------------------------------------ filters ----
    filter_values: dict[str, list[str]] = {}
    for name, vals in values.items():
        sexes = _sex_levels(catalog.col(name))
        forms = [f for v in vals for f in (_norm_text(v).strip(), *_SEX_WORDS.get(sexes.get(v, ""), ()))]
        explicit = any(re.search(rf"\b{_FILTER_LEAD}\b[\w ]{{0,25}}?\b{re.escape(f)}", _norm_text(question)) for f in forms)
        # "and for girls?" narrows what was asked; so does naming one group in a question about how two columns move
        explicit = explicit or bool(previous and _ONLY_THESE.match(question)) or intent in ("relationship", "paired")
        if explicit and len(vals) == 1:
            filter_values[name] = vals
    factor_values = {n: v for n, v in values.items() if n not in filter_values}

    # ------------------------------------------------------------ target -----
    mentioned_measures = [h.column for h in measures]
    ambiguous_measures = [g for g in ambiguous if all(c in catalog.measures for c in g)]
    target = None
    performance_word = bool(q_words & (SCORE_TOKENS | {"academic", "scoring", "perform", "performing", "performed", "result"})) \
        or bool(re.search(r"\bscor(?:e|es|ing|ed)\b|\bperform|\bachievement\b|\battainment\b", question, re.I)) \
        or bool(re.search(r"\boutcomes?\b", question, re.I) and _EDUCATION.search(question) and not outcome_flags) \
        or bool(_FARING.search(question) and _EDUCATION.search(question) and not hits and not values and previous is None
                and (series_columns(catalog) or catalog.families))
    pair_intent = intent in ("relationship", "paired")
    holding = _RX["controlled"].search(question)
    if holding and not pair_intent:
        # "the default rate by sex after controlling for education": what is held fixed is never the outcome
        before_cut = {h.column for h in measures if h.first < len(_words(question[:holding.start()]))}
        if before_cut or outcome_flags:
            mentioned_measures = [m for m in mentioned_measures if m in before_cut]

    if cut:
        target = cut
        mentioned_measures = [c for c in mentioned_measures if c not in cut["columns"]]
        if intent not in ("rank", "compare", "driver", "controlled", "interaction"):
            intent = plan.intent = "aggregate"
        elif intent == "driver" and re.search(r"\b(?:what|which) (?:share|percentage|proportion|fraction)\b|\bhow many\b",
                                              question, re.I):
            intent = plan.intent = "aggregate"
    if re.search(r"\bmost (?:common|frequent|popular)\b|\bhow often\b", question, re.I) and categories and not cut:
        subject = categories[0].column
        intent = plan.intent = "distribution"
        target = column_target(catalog, df, subject)
        categories = categories[1:]
    if ratio:
        target = ratio_target(ratio)
        if ratio.get("per_quantity"):
            target["per_quantity"] = True
        mentioned_measures = [c for c in mentioned_measures if c not in ratio["columns"]]
        plan.assumptions.append(f"{ratio['name'].capitalize()} is computed as {ratio['numerator']} / {ratio['denominator']}.")
        if ratio.get("per_quantity") and intent in ("compare", "") \
                and not [h for h in categories if h.column not in ratio["columns"]]:
            intent = plan.intent = "aggregate"           # one overall figure, not a comparison nobody asked for

    chosen_by_user = re.search(r"\(use ([^)]+)\)\s*$", question)
    chosen_by_user = bool(chosen_by_user and chosen_by_user.group(1) in catalog.columns)
    for g in ambiguous_measures:
        if target is None and not chosen_by_user \
                and not (len(g) > 1 and any(set(g) <= set(f) for f in catalog.families.values())):
            plan.clarification = {
                "reason": f"Your question could mean more than one column: {', '.join(g)}. Name one of: {', '.join(g)}.",
                "options": _options([(label(c), f"{question.rstrip('?. ')} (use {c})") for c in g])}
            return plan
    explicit_use = re.search(r"\(use ([^)]+)\)\s*$", question)
    if explicit_use and explicit_use.group(1) in catalog.columns:
        target = column_target(catalog, df, explicit_use.group(1), plan.aggregation)

    explicit = bool(explicit_use and explicit_use.group(1) in catalog.columns)
    # "do past failures affect grades?": the named number is the cause, and the outcome is the unnamed score
    loose = re.search(r"\b(?:affect\w*|impact\w*|influenc\w*|help\w*|improv\w*)\s+(?:\w+\s+){0,2}?(?:grades?|marks|scores?|"
                      r"performance|results)\b", question, re.I)
    if loose and target is None and mentioned_measures and \
            all(h.first < len(_words(question[:loose.start()])) for h in measures):
        mentioned_measures = []
    if target is None and mentioned_measures and not pair_intent:
        chosen = mentioned_measures[0]
        if len(mentioned_measures) > 1:
            after = re.search(r"\b(?:associated with|relat\w+ to|affect\w*|impact\w*|influenc\w*|difference to|effect on|on)\b", question, re.I)
            later = [h.column for h in measures if after and h.first >= len(_words(question[:after.start()]))]
            chosen = later[0] if later else mentioned_measures[0]
        target = column_target(catalog, df, chosen, plan.aggregation)
    if target is None and outcome_flags and not pair_intent:
        target = column_target(catalog, df, outcome_flags[0].column)
    if target is None and not pair_intent and not mentioned_measures and not values:
        coded = [h for h in categories if catalog.col(h.column).scale == column_scale.CODE]
        if len(coded) == 1 and len(categories) <= 2:
            # "why is reason for absence ...", "factors associated with marital status": the codes are the subject, unless
            # the question lists something by them
            before = " ".join(_words(question)[:coded[0].first])
            listed_by = re.search(r"\b(?:by|per|between|across|within|each)$", before)
            about = intent in ("driver", "distribution", "aggregate") and not listed_by and len(categories) == 1
            effect = re.search(r"\b(?:difference to|effect on|associated with|related to|affects?|influences?)$", before)
            if about or effect:
                target = column_target(catalog, df, coded[0].column)
    stood_in = False        # the target is the only score-like column, taken for a "performance" nobody tied to it
    if target is None and performance_word and not pair_intent:
        fams = catalog.families
        scored = [m for m in _measure_candidates(catalog) if set(catalog.col(m).tokens) & SCORE_TOKENS]
        if len(fams) >= 1:
            token = max(fams, key=lambda t: len(fams[t]))
            if previous is None or not previous.target:
                target = composite_target(catalog, token, fams[token])
                plan.assumptions.append(f"'{'performance' if re.search('perform', question, re.I) else 'scores'}' is read as "
                                        f"the {target['label']} (each record's mean of those columns). Name one column to "
                                        "look at it alone.")
        elif len(scored) == 1:
            target = column_target(catalog, df, scored[0], plan.aggregation)
            stood_in = True
            plan.assumptions.append(f"Performance is read as '{scored[0]}', the only score-like column.")

    # no column matched, but a word of the question appears in a column's name
    if target is None and not hits and not ambiguous and not values and previous is None and ratio is None \
            and not performance_word and not revenue.asks_revenue(question) and intent in ("driver", "rank", "compare", "distribution"):
        found, said = named_in_part(question, catalog)
        if len(found) == 1:
            target = column_target(catalog, df, found[0], plan.aggregation)
            plan.assumptions.append(f"'{said[0]}' is read as the column '{found[0]}', the only one with that word in its name.")
        elif 2 <= len(found) <= 8:
            found.sort(key=lambda c: (not any(_same(w, catalog.col(c).tokens[0]) or _synonym(w, catalog.col(c).tokens[0]) for w in said)))
            plan.clarification = {
                "reason": f"'{', '.join(said)}' appears in more than one column. Which is the outcome? Name one of: {', '.join(found)}.",
                "options": _options([(label(c), f"{plan.question.rstrip('?. ')} (use {c})") for c in found])}
            return plan

    # "which reason has the most hours?": one word left over names the only number whose name carries it
    if target is None and not mentioned_measures and categories and intent in ("rank", "contribution") and ratio is None \
            and not revenue.asks_revenue(question) and not performance_word:
        claimed = {i for h in hits for i in h.at}
        spare = [w for i, w in enumerate(_words(question)) if i not in claimed and len(w) >= 4 and w not in _NOT_SUBJECTS]
        fits = [m for m in _measure_candidates(catalog) if m not in groupable and any(
            t not in GENERIC_TOKENS and len(t) >= 4 and alike(w, t) for w in spare for t in catalog.col(m).tokens)]
        if len(fits) == 1:
            target = column_target(catalog, df, fits[0], plan.aggregation)
            plan.assumptions.append(f"The outcome is read as '{fits[0]}', the only number whose name carries that word.")

    # a subject or a score asked about that no column is named after: ask, never substitute another column
    series = series_columns(catalog)
    # "why do some students fail?" is about not passing; a column counting earlier failures is only one reading of it
    if not explicit and series and mentioned_measures and _FAILING.search(question) \
            and all("fail" in c.lower() for c in mentioned_measures):
        choices = [*series[:3], *mentioned_measures]
        plan.clarification = {
            "reason": f"'Fail' could mean a low result or the figure recorded in {', '.join(mentioned_measures)}. Which is the "
                      f"outcome? Name one of: {', '.join(choices)}.",
            "options": _options([(label(c), f"{plan.question.rstrip('?. ')} (use {c})") for c in choices])}
        return plan
    unknown = next((w for w in re.findall(r"[a-z]+", question.lower()) if w in SUBJECTS and not any(
        _same(t, c) or _synonym(t, c) for t in _words(w) for col in catalog.columns.values() for c in col.tokens)
        and not any(w in str(v).lower() for col in catalog.columns.values() for v in col.values)), None)
    unnamed_score = performance_word and not explicit and not pair_intent and intent not in ("quality", "cohort", "funnel") \
        and (target is None or target.get("kind") == "composite")
    # "maths scores" must not become whichever column is a score or grade: the question's subject is not in its name, and
    # the only words that matched it are the general ones for a result
    asked = _words(question)
    borrowed = bool(unknown and mentioned_measures) and all(
        all(any(_same(asked[i], t) for t in SCORE_TOKENS) for i in h.at if i < len(asked))
        for h in measures if h.column in mentioned_measures)
    if borrowed or (unknown and stood_in):
        mentioned_measures, target = [], None
    if not explicit and not mentioned_measures and ((unknown and (target is None or target.get("kind") == "composite"))
                                                     or (unnamed_score and target is None and series)):
        scored = [m for m in _measure_candidates(catalog) if set(catalog.col(m).tokens) & SCORE_TOKENS]
        choices = series or next(iter(sorted(catalog.families.values(), key=len, reverse=True)), None) or []
        choices = [*choices, *[m for m in scored if m not in choices]] or _measure_candidates(catalog)
        lead = f"No column is named after '{unknown}'. " if unknown else "No column is named as the score or grade. "
        note = (f"{', '.join(reversed(choices))} are numbered columns on one scale. " if choices == series else "")
        plan.clarification = {
            "reason": lead + note + f"Which column is the outcome? Name one of: {', '.join(choices[:8])}.",
            "options": _options([(label(c), f"{plan.question.rstrip('?. ')} (use {c})") for c in choices])}
        return plan
    if unknown:
        plan.assumptions.append(f"No column is named after '{unknown}'; only the columns named in the question are used.")

    # revenue asked about where no column is matched as revenue: it may be a recorded amount under another name, or
    # calculable record by record from a quantity and a unit price
    money = None
    if ratio is None and intent not in ("quality", "cohort", "funnel") and revenue.asks_revenue(question) \
            and not any(revenue.is_amount_column(h.column) and catalog.col(h.column).kind == "numeric" for h in hits):
        money = revenue.derive(df, [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
                                    and not pd.api.types.is_bool_dtype(df[c])])
    if money is not None and money.recorded == calc.COLUMN:     # already worked out for this investigation
        target = column_target(catalog, df, calc.COLUMN, plan.aggregation)
        mentioned_measures, absent = [], None
    elif money is not None:
        if not money.ok:
            plan.clarification = {"reason": money.problem, "options": []}
            return plan
        if intent != "temporal_change":
            plan.unanswerable = (f"No column in this dataset records revenue. It can be worked out as "
                                 f"{money.label.partition('(')[2].rstrip(')') or money.recorded} for a comparison of two periods "
                                 "(ask why revenue changed between them) and for questions about groups or factors over all the "
                                 "records; a trend or season needs a revenue column.")
            return plan
        target = {"kind": "derived", "columns": money.columns, "agg": "formula", "additive": True, "label": "revenue",
                  "formula": money.formula, "metric_label": money.label}
        mentioned_measures, absent = [], None
        plan.assumptions += money.notes

    # a business measure asked about by name that no column records
    if absent and target is None and intent not in ("quality", "cohort", "funnel"):
        have = _measure_candidates(catalog)
        plan.unanswerable = (f"No column in this dataset records {absent}, so this question cannot be answered "
                             "from it." + (f" Numeric columns available: {', '.join(have[:8])}." if have else
                                           " The dataset has no numeric column."))
        return plan

    if target is None and previous and previous.target and not pair_intent:
        if previous.target.get("kind") == "metric" and intent != "temporal_change":
            plan.clarification = {
                "reason": f"The question before measured '{previous.target['label']}', a figure computed over many records, "
                          "which can be compared between periods but not analysed record by record. Name a column for this "
                          "question.", "options": _options([(q, q) for q in catalog.examples])}
            return plan
        if previous.target.get("kind") not in derived.SPECIAL_KINDS or intent in ("rank", "aggregate", "contribution", "compare"):
            target = previous.target
            if target.get("kind") in derived.SPECIAL_KINDS and intent == "compare":
                intent = plan.intent = "rank"
            plan.assumptions.append(f"Still about the {target['label']}, from the question before.")

    # "how is attendance affecting math?" must not quietly become a question about math alone
    if absent and target is not None and intent not in ("quality", "cohort", "funnel"):
        if re.search(r"affect|impact|influenc|\beffect\b|\brelat|difference to", question, re.I):
            plan.unanswerable = f"No column in this dataset records {absent}, so its association cannot be measured."
            return plan
        plan.assumptions.append(f"No column records {absent}, so it is not examined.")

    if target and target.get("kind") == "column" and re.search(r"\brates?\b|\bshare\b|\bpercentage\b|\bproportion\b", question, re.I):
        flag = catalog.col(target["columns"][0])
        if flag.kind == "boolean" and flag.minimum == 0 and flag.maximum == 1:
            target = {"kind": "rate", "columns": [flag.name], "level": "1", "agg": "rate",
                      "label": f"rate of {label(flag.name)} (share of records marked 1)"}

    # ------------------------------------------------------------ factors ----
    target_cols = set((target or {}).get("columns", []))
    dims = [h.column for h in categories if h.column not in target_cols and h.column not in filter_values]
    for name in factor_values:
        if name not in dims and name not in target_cols:
            dims.append(name)
    # the words after "controlling for ..." name what to hold fixed, not the groups
    ctl = _RX["controlled"].search(question)
    controls: list[str] = []
    if ctl:
        cut = len(_words(question[:ctl.start()]))
        controls = [h.column for h in hits if h.first >= cut and h.column not in target_cols]
        dims = [d for d in dims if d not in controls]
    stratify = None
    split = re.search(r"\b(?:by|within|for each|across|broken down by|split by)\s+(.+)$", question, re.I)
    split_cols = [h.column for h in column_hits(split.group(1), catalog)[0] if h.column in catalog.dimensions] if split else []

    factor, levels, focus = None, None, None
    same = bool(_SAME_GROUPS.search(question))
    if previous and previous.factor and previous.factor in catalog.columns and \
            (same or (not dims and intent in ("compare", "controlled", "interaction", "rank", "driver", "distribution"))
             or (split_cols and previous.factor not in split_cols and set(dims) <= set(split_cols))):
        inherit = same or (split_cols and elliptical) or not dims or intent in ("controlled", "interaction")
        if inherit and (intent not in ("driver", "rank") or same or previous.intent == intent):
            factor, levels, focus = previous.factor, previous.levels, previous.focus
            extra = [d for d in (split_cols or dims) if d != factor]
            if extra and intent not in ("controlled",):
                stratify = extra[0]
                intent = plan.intent = "compare" if intent in ("compare", "rank", "driver", "distribution") else intent
            plan.assumptions.append(f"The groups are the same as before: {label(factor)}"
                                    + (f" ({' vs '.join(levels)})" if levels else "") + ".")
    if factor is None:
        two_valued = [(n, v) for n, v in factor_values.items() if len(v) >= 2 and n not in target_cols]
        one_valued = [(n, v) for n, v in factor_values.items() if len(v) == 1 and n not in target_cols]
        if two_valued:
            factor, levels = two_valued[0][0], two_valued[0][1][:2]
        elif dims:
            free = [d for d in dims if d not in factor_values]
            if free:
                factor = free[0]
                if len(free) > 1 and intent in ("compare", "controlled", "interaction"):
                    stratify = free[1]
            else:
                factor = dims[0]
            if factor in factor_values:
                focus = factor_values[factor][0]
            for name, vals in one_valued:
                if name != factor and intent != "temporal_change":
                    filter_values[name] = vals
        elif one_valued:
            factor, focus = one_valued[0][0], one_valued[0][1][0]
    if factor and split_cols and split_cols[0] != factor and stratify is None and intent in ("compare", "interaction"):
        stratify = split_cols[0]
    if intent == "temporal_change" or intent in ("trend", "seasonality", "change_point"):
        for name, vals in factor_values.items():
            filter_values[name] = vals
        factor, levels, focus = None, None, None

    plan.factor, plan.levels, plan.focus, plan.stratify = factor, levels, focus, stratify
    plan.dimensions = [d for d in dims if d not in filter_values]
    if intent == "compare" and not factor_values and not (previous and previous.factor == factor):
        apart = separate_groupings(question, hits, plan.dimensions)
        if apart:
            plan.separate, plan.factor, plan.stratify = apart, apart[0], None
            plan.assumptions.append(
                f"Read as {len(apart)} separate comparisons, one for each of {', '.join(label(c) for c in apart)}. To compare "
                f"{label(apart[0])} inside each level of {label(apart[1])}, ask for it “within each {label(apart[1])}”.")
    if not controls and previous and intent == "controlled" and previous.intent == "controlled" and previous.factor == factor:
        controls = list(previous.controls)
    if not controls and previous and intent == "relationship" and previous.intent == "relationship" and previous.controls:
        controls = [c for c in previous.controls if c not in {h.column for h in hits}]
        if controls:
            plan.assumptions.append(f"Still holding {', '.join(label(c) for c in controls)} fixed, from the question before.")
    plan.controls = controls
    if intent == "controlled" and factor is None and \
            len({h.column for h in hits if h.column in catalog.measures and h.column not in controls}) >= 2:
        # two numbers and something held fixed: a partial relationship, not a difference between groups
        intent = plan.intent = "relationship"

    filters = list(previous.filters) if previous and not _CLEAR_FILTERS.search(question) else []
    for name, vals in filter_values.items():
        filters = [f for f in filters if f["column"] != name]
        filters.append({"column": name, "op": "==", "value": vals[0]} if len(vals) == 1
                       else {"column": name, "op": "in", "value": vals})
    filters = [f for f in filters if f["column"] in catalog.columns and f["column"] != plan.factor
               and f["column"] != plan.stratify]
    if previous and previous.filters and filters:
        kept = [f for f in filters if f in previous.filters]
        if kept:
            plan.assumptions.append("Filter carried over from the question before: "
                                    + ", ".join(f"{f['column']} {f['op']} {f['value']}" for f in kept) + ".")
    plan.filters = filters
    plan.target = target

    plan = _complete(plan, df, catalog, hits, previous)
    _scale_notes(plan, catalog)
    return plan


def _counting(plan: Plan, question: str, catalog: Catalog, wanted: dict, hits: list[Hit], values: dict,
              groupable: list[str]) -> Plan | None:
    """"How many orders?", "which country has the most customers?": records or distinct values, in total or by group."""
    column = wanted["column"]
    start = len(_words(question[:wanted["span"][0]]))
    stop = len(_words(question[:wanted["span"][1]]))
    others = [h for h in hits if h.column != column and not set(h.at) <= set(range(start, stop))]
    if any(h.column in catalog.measures and h.column not in groupable for h in others):
        return None                          # a number is named: the question is about it, not about how many
    # any column of labels can be counted over, however many it has
    groups = [h.column for h in others if h.column in groupable or catalog.col(h.column).kind in ("category", "text")]
    superlative = re.search(r"\b(?:most|fewest|highest|lowest|largest|smallest|least|top)\b", question, re.I)
    filters = []
    for name, vals in values.items():
        if name in groups and (len(vals) > 1 or superlative):
            continue
        if len(vals) == 1:
            filters.append({"column": name, "op": "==", "value": vals[0]})
            groups = [g for g in groups if g != name]
        else:
            filters.append({"column": name, "op": "in", "value": vals})
    if superlative and not groups:
        return None
    plan.target = {"kind": "count", "columns": [column] if column else [], "agg": "count_distinct" if column else "count",
                   "label": f"number of {wanted['noun']}"}
    plan.factor = groups[0] if groups else None
    plan.dimensions = groups
    plan.intent = "rank" if plan.factor and superlative else "aggregate"
    plan.direction = "low" if re.search(r"\b(?:fewest|lowest|smallest|least)\b", question, re.I) else "high"
    plan.filters = filters
    if column:
        plan.assumptions.append(f"{wanted['noun'].capitalize()} are counted as the different values of '{column}'.")
    elif wanted["noun"] != "records":
        plan.assumptions.append(f"No column identifies {wanted['noun']}, so each record is counted as one.")
    return plan


def _scale_notes(plan: Plan, catalog: Catalog) -> None:
    """What the kind of number in the outcome means for the answer: codes are not averaged, ordered steps are averaged
    only on an assumption."""
    for target in (plan.target, plan.other):
        for name in (target or {}).get("columns", []) if (target or {}).get("kind") != "ratio" else []:
            col = catalog.columns.get(name)
            if col is None:
                continue
            if col.scale == column_scale.CODE:
                note = (f"'{name}' holds category codes ({col.scale_reason}), so it is not averaged; the records holding each "
                        "code are looked at.")
            elif col.scale == column_scale.ORDINAL:
                note = (f"'{name}' is an ordered scale ({col.scale_reason}): an average of its steps assumes they are equally "
                        "spaced.")
            elif col.scale == column_scale.UNCLEAR:
                note = (f"'{name}' holds {col.scale_reason.split(';')[0]}, and its name does not say whether they are ratings, "
                        "counts or category codes. Any average of it assumes they are quantities; if they are codes, "
                        "count and group by them instead.")
            else:
                continue
            if note not in plan.assumptions:
                plan.assumptions.append(note)


_GROUPS_ASKED = re.compile(r"\b(?:between|across|among)\s+(?:the |our |different |all )?groups?\b|"
                           r"\bgroup differences?\b|\bdiffer\w*\s+between\s+(?:the )?groups\b", re.IGNORECASE)
_COMPARE_WHO = re.compile(r"\bcompar\w*\s+(?:the |our |all |different )?(employee|customer|client|user|student|patient|member|"
                          r"borrower|worker|account|person|people|staff|record)s?\b", re.IGNORECASE)
_SCREENS = re.compile(r"perform|\bscor|grade|\bmarks?\b|result|achiev|attainment|\boutcomes?\b", re.IGNORECASE)


def _focus_measures(catalog: Catalog) -> list[str]:
    """The numbers worth comparing groups on, the likeliest first: outcomes and scores, then amounts, then other
    quantities, ordered scales last. Codes, identifiers and yes/no columns are not among them."""
    found = [m for m in catalog.measures if catalog.col(m).kind == "numeric" and catalog.col(m).unique > 2]
    outcome = semantics._OUTCOME_WORDS | SCORE_TOKENS
    return sorted(found, key=lambda m: (catalog.col(m).scale == column_scale.ORDINAL,
                                        not set(catalog.col(m).tokens) & outcome,
                                        catalog.col(m).unique <= column_scale.MAX_STEPS, catalog.col(m).role != "amount"))


def _which_comparison(plan: Plan, df: pd.DataFrame, catalog: Catalog) -> bool:
    """For "compare customers across groups" or "is there a difference between groups": settle the measure and the
    grouping when the data leaves one choice, and ask about exactly what is open when it does not. True when the plan
    now holds the question to ask."""
    asked = _without_column_names(plan.question, catalog)
    who = _COMPARE_WHO.search(asked)
    generic = bool(_GROUPS_ASKED.search(asked)) or bool(who and not plan.factor)
    if not generic or plan.levels or plan.separate or _SCREENS.search(plan.question) \
            or (_EDUCATION.search(plan.question) and _FARING.search(plan.question)) \
            or re.search(r"\b(?:two|these|those|same|selected) groups\b", plan.question, re.I):
        return False
    target = plan.target if (plan.target or {}).get("kind") == "column" else None
    if plan.target and target is None:
        return False
    used = set((target or {}).get("columns", []))
    groups = sorted((d for d in catalog.dimensions if d not in used), key=lambda d: not 2 <= catalog.col(d).unique <= 12)
    if not groups:
        plan.unanswerable = "There is no grouping column in this dataset, so there are no groups to compare."
        return True
    measures = list(used) or _focus_measures(catalog)
    if not target and (not measures or any(set(f) >= set(measures) for f in catalog.families.values())):
        return False                       # nothing numeric, or one family of scores, which is read together
    note = ""
    if who:
        noun = {"people": "person"}.get(who.group(1).lower(), who.group(1).lower())
        ids = [c for c in catalog.identifiers if noun in catalog.col(c).tokens]
        if ids and catalog.col(ids[0]).unique < 0.95 * catalog.rows:
            note = f"'{ids[0]}' repeats, so single records are compared, not each {noun}'s totals."
        elif not ids and noun != "record" and not any(noun in c.tokens for c in catalog.columns.values()):
            many = {"person": "people", "staff": "staff"}.get(noun, f"{noun}s")
            note = f"No column is named for {many}, so the records are compared as they are."
    if note and note not in plan.assumptions:
        plan.assumptions.append(note)
    revenue_too = not target and calc.calculation(df)[0] is not None
    if revenue_too:
        measures = ["revenue", *measures]
    if len(measures) == 1 and not target:
        plan.target = target = column_target(catalog, df, measures[0], plan.aggregation)
        plan.assumptions.append(f"'{measures[0]}' is the only measure, so it is the one compared.")
    if plan.factor is None and len(groups) == 1:
        plan.factor = groups[0]
        plan.assumptions.append(f"'{groups[0]}' is the only grouping column.")
    if target and plan.factor:
        plan.intent = "compare"
        return False

    def ask(measure: str, group: str) -> str:
        suffix = "" if measure == "revenue" and revenue_too else f" (use {measure})"
        return f"Is there a difference in {measure} between {group} groups?{suffix}"

    def named(found: list[str]) -> str:
        return ", ".join(found[:6]) + (f" and {len(found) - 6} more" if len(found) > 6 else "")

    lead = f"{note} " if note else ""
    if target:
        column = target["columns"][0]
        options = [(f"By {label(g)}", ask(column, g)) for g in groups[:5]]
        options.append(("Each grouping on its own", f"Compare {column} " + " and ".join(f"by {g}" for g in groups[:4])
                        + f" (use {column})"))
        reason = f"Which groups should {label(column)} be compared between? Name one of: {named(groups)}."
    elif plan.factor:
        options = [(label(x), ask(x, plan.factor)) for x in measures[:6]]
        reason = f"Which measure should be compared between {label(plan.factor)} groups? Name one of: {named(measures)}."
    else:
        options = [(f"{label(x)} by {label(g)}", ask(x, g)) for x in measures[:3] for g in groups[:2]]
        reason = (f"Which measure should be compared, and between which groups? Measures: {named(measures)}. Groupings: "
                  f"{named(groups)}.")
    plan.clarification = {"reason": lead + reason, "options": _options(options)}
    return True


def _order_value(plan: Plan, df: pd.DataFrame, catalog: Catalog) -> tuple[dict | None, bool]:
    """(revenue per order as a ratio, False), or (None, True) after saying on the plan what has to be settled first."""
    money = [m for m in catalog.measures if revenue.is_amount_column(m) and catalog.col(m).additive]
    orders = [n for n, c in catalog.columns.items()
              if c.kind in ("identifier", "text") and set(c.tokens) & {"order", "invoice", "transaction", "basket"}]
    chosen = re.search(r"\(orders by ([^)]+)\)", plan.question)
    if chosen and chosen.group(1) in orders:
        orders = [chosen.group(1)]
    plan.intent = "driver"
    if len(money) != 1:
        plan.unanswerable = ("Order value needs one revenue figure for each record, and this dataset has "
                             + ("none that can be read or calculated." if not money else
                                f"more than one ({', '.join(money)}). Ask about one of them by name."))
        return None, True
    if len(orders) > 1:
        plan.clarification = {
            "reason": f"More than one column could identify an order ({', '.join(orders)}). Which one counts the orders?",
            "options": _options([(f"Orders by {label(c)}", f"{plan.question.rstrip('?. ')} (orders by {c})") for c in orders])}
        return None, True
    if not orders:
        column = money[0]
        plan.clarification = {
            "reason": f"No column identifies orders, so records cannot be grouped into orders. If each record is one order, ask "
                      f"about {label(column)}.",
            "options": _options([(f"What is associated with {label(column)}", f"Which factors are associated with {column}?")])}
        return None, True
    plan.intent = ""
    plan.assumptions.append(f"Average order value is {money[0]} added up and divided by the number of different "
                            f"'{orders[0]}' values; every such value counts as an order, returns and cancellations included.")
    return {"name": "average order value", "words": ["order value"], "numerator": f'sum("{money[0]}")',
            "denominator": f'count_distinct("{orders[0]}")', "columns": [money[0], orders[0]], "percent": False}, False


def _listed_by(plan: Plan, df: pd.DataFrame, catalog: Catalog) -> list[str]:
    """Columns that could identify the things the question lists revenue by ("top products": the product columns)."""
    taken = {*(plan.target or {}).get("columns", []), *(plan.calculated or {}).get("inputs", []), *catalog.dates}
    return calc.grouping_candidates(re.sub(r"\([^)]*\)", "", plan.question), list(df.columns), taken)[0]


def _money_total(plan: Plan, df: pd.DataFrame, catalog: Catalog) -> bool:
    """Whether the question asks for amounts added up by group: "which region generates the most revenue" is answered by
    totals, which a ranking of average records can get backwards."""
    t = plan.target or {}
    if t.get("kind") != "column" or plan.aggregation == "mean" or plan.levels:
        return False
    if not revenue.is_amount_column(t["columns"][0]):
        # "which reason has the most hours": a total of an amount that adds up, asked for in so many words
        said = [w for w in cat.tokens(t["columns"][0]) if len(w) >= 4 and w not in GENERIC_TOKENS]
        asked = re.sub(r"\((?:use|group by) [^)]+\)", "", plan.question).lower()
        return bool(t.get("additive") and plan.factor and said and plan.intent in ("rank", "contribution", "compare")
                    and re.search(rf"\b(?:most|fewest|total)\s+(?:\w+\s+){{0,2}}?(?:{'|'.join(said)})", asked))
    asked = re.sub(r"\((?:use|group by) [^)]+\)", "", plan.question)
    if plan.intent == "contribution":                        # already about totals; only the column may need settling
        return bool(plan.factor or plan.dimensions)
    if not calc.wants_totals(asked):
        return False
    if plan.intent in ("rank", "compare", "contribution", "segments"):
        return True
    # "top products by revenue" is read as asking for factors, and "total revenue by country" as asking for one figure
    return plan.intent in ("driver", "aggregate") and bool(plan.factor or _listed_by(plan, df, catalog)
                                                           or calc.names_a_grouping(asked))


def _totals(plan: Plan, df: pd.DataFrame, catalog: Catalog, named: set[str]) -> Plan:
    target = plan.target["columns"][0]
    chosen = re.search(r"\(group by ([^)]+)\)", plan.question)
    chosen = chosen.group(1) if chosen and chosen.group(1) in df.columns else None
    noun = calc.grouping_candidates(re.sub(r"\([^)]*\)", "", plan.question), list(df.columns), {target})[1]
    candidates = _listed_by(plan, df, catalog)
    factor = plan.factor if plan.factor != target else None
    asked = [d for d in plan.dimensions if d in named and d != target]
    if factor not in named and len(asked) == 1:              # "and by channel?" lists by the column now named
        factor = plan.factor = asked[0]
        plan.focus = None
    if factor and plan.focus and candidates and factor not in {chosen, *candidates}:
        # "which items sell most in the West": the group named narrows the records, and the items are what is listed
        plan.filters = [*plan.filters, {"column": factor, "op": "==", "value": plan.focus}]
        factor, plan.focus = None, None
    factor = chosen or factor
    if factor is None and len(candidates) == 1:
        factor = candidates[0]
    dims = [d for d in catalog.dimensions if d != target]
    if factor is None and not candidates and len(dims) == 1:
        factor = dims[0]
    if factor is None:
        options = candidates or dims[:6]
        if not options:
            plan.unanswerable = "There is no grouping column in this dataset, so there are no groups to add revenue up by."
            return plan
        why = f"More than one column could identify the {noun}s ({', '.join(candidates)}). " if candidates else ""
        plan.clarification = {"reason": f"{why}By which column should revenue be added up? Name one of: {', '.join(options)}.",
                              "options": _options([(f"By {label(c)}", f"{plan.question.rstrip('?. ')} (group by {c})")
                                                   for c in options])}
        return plan
    if factor in candidates and noun:
        plan.assumptions.append(f"'{noun}s' are read from the column '{factor}'.")
    plan.intent, plan.factor, plan.aggregation, plan.stratify, plan.separate = "contribution", factor, "sum", None, []
    plan.target = {**plan.target, "agg": "sum"}
    plan.assumptions.append(f"Groups are ordered by their total {label(target)}. To compare the size of a typical record "
                            "instead, ask for the average.")
    return plan


def _complete(plan: Plan, df: pd.DataFrame, catalog: Catalog, hits: list[Hit], previous: Plan | None) -> Plan:
    """Fill what the intent needs, or ask for it / say why it cannot be done."""
    q = plan.question.rstrip("?. ")
    intent = plan.intent
    measures = _measure_candidates(catalog)

    def need_target() -> bool:
        if plan.target is not None:
            return True
        if len(measures) == 1:
            plan.target = column_target(catalog, df, measures[0], plan.aggregation)
            plan.assumptions.append(f"'{measures[0]}' is the only numeric measure, so it is the one examined.")
            return True
        fams = catalog.families
        # "why is this the way?" names no outcome at all; one is assumed only when the question says what it is about
        about_something = bool(hits or plan.factor or plan.filters) or intent != "driver" or \
            re.search(r"perform|scor|result|grade|mark|academic|achiev|doing|groups?\b|students?\b", plan.question, re.I)
        if about_something and len(fams) == 1 and set(next(iter(fams.values()))) >= set(measures):
            token = next(iter(fams))
            plan.target = composite_target(catalog, token, fams[token])
            plan.assumptions.append(f"No column was named, so the {plan.target['label']} is examined.")
            return True
        if fams and intent in ("compare", "rank", "controlled") and plan.factor:
            token = max(fams, key=lambda t: len(fams[t]))
            plan.target = composite_target(catalog, token, fams[token])
            plan.assumptions.append(f"No measure was named, so the {plan.target['label']} is compared.")
            return True
        if not measures:
            outcomes = [d for d in catalog.dimensions if set(catalog.col(d).tokens) & semantics._OUTCOME_WORDS]
            if len(outcomes) == 1:
                plan.target = column_target(catalog, df, outcomes[0])
                return True
            if not catalog.dimensions:
                plan.unanswerable = "The dataset has no numeric column and no grouping column, so there is nothing to compare."
                return False
            options = [(label(d), f"{q} (for {label(d)})") for d in catalog.dimensions[:6]]
            plan.clarification = {"reason": "The dataset has no numeric column. Which column is the outcome? Name one of: "
                                            + ", ".join(catalog.dimensions[:8]) + ".", "options": _options(options)}
            return False
        results = series_columns(catalog)
        ordered = sorted(measures, key=lambda m: (results.index(m) if m in results else len(results),
                                                  not (set(catalog.col(m).tokens) & SCORE_TOKENS
                                                       or set(catalog.col(m).tokens) & semantics._OUTCOME_WORDS)))
        plan.clarification = {
            "reason": "The question does not name exactly one numeric column of this dataset. Name one of: "
                      + ", ".join(ordered[:16]) + (" …" if len(ordered) > 16 else "") + ".",
            "options": _options([(label(m), f"{q} (use {m})") for m in ordered])}
        return False

    dims = [d for d in catalog.dimensions if d not in (plan.target or {}).get("columns", [])]

    if intent == "quality":
        return plan
    if intent in ("cohort", "funnel"):
        cap = next(c for c in catalog.capabilities if c["id"] == intent)
        if not cap["available"]:
            plan.unanswerable = f"A {intent} analysis is not possible on this dataset: {cap['reason']}."
        return plan

    if catalog.rows < 3:
        plan.unanswerable = f"The dataset has only {catalog.rows} row(s); no comparison or relationship can be measured."
        return plan

    if intent in ("temporal_change", "trend", "seasonality", "change_point"):
        if previous and previous.time_column in catalog.dates and not any(h.column in catalog.dates for h in hits):
            plan.time_column = previous.time_column
        else:
            plan.time_column = _date_column(plan.question, catalog, hits, plan)
        if plan.time_column is None:
            years = [d for d in catalog.dimensions if catalog.col(d).kind == "year"]
            over_years = bool(re.search(r"\bover (?:the )?(?:years|time)\b|\byear by year\b|\beach year\b|\btrend", plan.question, re.I))
            if len(years) == 1 and (intent in ("trend", "change_point") or (intent == "temporal_change" and over_years)):
                if not need_target():
                    return plan
                plan.intent, plan.time_column, plan.grain = "trend" if intent == "temporal_change" else intent, years[0], "Y"
                plan.assumptions.append(f"The dataset has no date column; '{years[0]}' records the year, so figures are per year.")
                return plan
            if years and intent == "temporal_change":
                if not need_target():
                    return plan
                named = [str(v) for f in plan.filters if f["column"] == years[0]
                         for v in (f["value"] if isinstance(f["value"], list) else [f["value"]])]
                levels = sorted(named) if len(named) == 2 else sorted(catalog.col(years[0]).values)[-2:]
                plan.filters = [f for f in plan.filters if f["column"] != years[0]]      # the years are the groups
                plan.intent, plan.factor, plan.levels = "compare", years[0], levels
                plan.assumptions.append(f"The dataset has no date column, but '{years[0]}' records years, so {levels[0]} and "
                                        f"{levels[1]} are compared as two groups of records.")
                return plan
            alternatives = []
            t = (plan.target or {}).get("label")
            if t:
                dim = plan.filters[0]["column"] if plan.filters else (plan.dimensions[0] if plan.dimensions else
                                                                      next(iter(dims), None))
                if plan.filters:
                    v = plan.filters[0]["value"]
                    alternatives.append((f"Compare {v} with the rest", f"Why is {t} different in {v}?"))
                if dim:
                    alternatives.append((f"Compare by {label(dim)}", f"Which {label(dim)} has the lowest {t}?"))
                alternatives.append((f"Factors associated with {t}", f"Which factors are associated with {t}?"))
            alternatives += [(e, e) for e in catalog.examples[:3]]
            plan.unanswerable = ("This dataset has no date column, so a change over time (a decrease, increase, trend or "
                                 "season) cannot be measured, and row order is not treated as time.")
            plan.clarification = {"reason": plan.unanswerable + " These questions can be answered from it instead:",
                                  "options": _options(alternatives)}
            return plan
        if not need_target():
            return plan
        if plan.target["kind"] in ("rate", "category") and intent == "temporal_change":
            plan.intent = "trend"
        return plan

    if intent in ("relationship", "paired"):
        named = [h.column for h in hits if (h.column in catalog.measures or h.column in catalog.dimensions)
                 and h.column not in plan.controls]
        numeric = [c for c in named if catalog.col(c).kind == "numeric"]
        if len(numeric) >= 2:
            x, y = numeric[0], numeric[1]
        elif len(named) >= 2:
            x, y = named[0], named[1]
        elif len(named) == 1 and plan.target and named[0] not in plan.target["columns"]:
            x, y = named[0], None
        else:
            x = y = None
        if len(named) == 1 and catalog.families and re.search(r"\bperform|\bscores?\b|\bresults?\b", plan.question, re.I):
            token = max(catalog.families, key=lambda t: len(catalog.families[t]))
            if named[0] not in catalog.families[token]:
                plan.intent, plan.factor = "compare", named[0] if named[0] in catalog.dimensions else None
                plan.target = composite_target(catalog, token, catalog.families[token])
                plan.assumptions.append(f"Performance is read as the {plan.target['label']}.")
                if plan.factor is None:
                    plan.intent, plan.other = "relationship", column_target(catalog, df, named[0])
                return plan
        pair_before = [previous.target["columns"][0], previous.other["columns"][0]] \
            if previous and previous.other and previous.target else []
        if len(named) == 1 and pair_before and named[0] not in pair_before:
            # one new column after a question about two: it either takes the place of its sibling, splits the pair into
            # groups, or the person has to say which of the two it goes with
            new = named[0]
            families = list(catalog.families.values()) + numbered_series(catalog)
            replaced = [c for c in pair_before if any({new, c} <= set(f) for f in families)]
            if len(replaced) == 1:
                kept = pair_before[1] if replaced[0] == pair_before[0] else pair_before[0]
                plan.target, plan.other = column_target(catalog, df, kept), column_target(catalog, df, new)
                plan.assumptions.append(f"'{new}' takes the place of '{replaced[0]}' from the question before.")
            elif new in dims and catalog.col(new).kind != "numeric":
                plan.target, plan.other, plan.stratify = previous.target, previous.other, new
                plan.assumptions.append(f"The same relationship is compared across {label(new)} groups.")
                return plan
            else:
                held = f" after controlling for {', '.join(previous.controls)}" if previous.controls else ""
                a, b = pair_before
                options = [(f"{label(new)} and {label(c)}", f"Is there a relationship between {new} and {c}{held}?")
                           for c in (b, a)]
                options.append((f"Hold {label(new)} fixed",
                                f"Is there a relationship between {a} and {b} after controlling for {new}?"))
                plan.clarification = {"reason": f"'{new}' was not part of the question before. Relate it to which column, "
                                                f"{b} or {a}, or hold it fixed while relating the two?",
                                      "options": _options(options)}
                return plan
        elif len(named) == 1 and previous and previous.target and previous.intent == "driver" \
                and named[0] not in previous.target["columns"] and catalog.col(named[0]).kind == "numeric":
            plan.target, plan.other = previous.target, column_target(catalog, df, named[0])
        elif y is None and x is None:
            if previous and previous.other and previous.target:
                plan.target, plan.other = previous.target, previous.other
            else:
                plan.clarification = {
                    "reason": "Which two columns should be related? Name two of: " + ", ".join((measures + dims)[:10]) + ".",
                    "options": _options([(f"{label(a)} and {label(b)}", f"Is there a relationship between {label(a)} and {label(b)}?")
                                         for i, a in enumerate(measures[:4]) for b in measures[i + 1:4]])}
                return plan
        elif y is None:
            plan.other = column_target(catalog, df, x)
        else:
            if catalog.col(x).kind != "numeric" and catalog.col(y).kind == "numeric":
                x, y = y, x
            plan.target, plan.other = column_target(catalog, df, x), column_target(catalog, df, y)
        if intent == "paired":
            scales = list(catalog.families.values()) + [series_columns(catalog)]
            same_scale = any({plan.target["columns"][0], plan.other["columns"][0]} <= set(f) for f in scales)
            a, b = catalog.col(plan.target["columns"][0]), catalog.col(plan.other["columns"][0])
            if not same_scale and not (set(a.tokens) & set(b.tokens)):
                plan.intent = "relationship"
                plan.assumptions.append(f"'{a.name}' and '{b.name}' are not recorded on a shared scale, so subtracting one "
                                        "from the other would mean nothing; their relationship is measured instead.")
        # "is X associated with Y" asks about Y: it is the outcome, so sentences read "Y is higher when X is higher"
        link = re.search(r"\b(?:associated|correlated)\s+with\b|\brelated\s+to\b", plan.question, re.I)
        if plan.intent == "relationship" and link:
            first = {h.column: h.first for h in hits}
            cut = len(_words(plan.question[:link.start()]))
            x, y = plan.target["columns"][0], plan.other["columns"][0]
            if x in first and y in first and first[x] < cut <= first[y] and catalog.col(y).kind == "numeric":
                plan.target, plan.other = plan.other, plan.target
        pair = {plan.target["columns"][0], plan.other["columns"][0]}
        if plan.factor in pair:
            plan.factor = None
        sides = [c for c in pair if c in catalog.dimensions and catalog.col(c).kind != "numeric"]
        if intent == "relationship" and len(pair) == 2 and len(sides) == 1:
            # a number against a grouping column is a comparison of the number between the groups
            number = next(c for c in pair if c != sides[0])
            if catalog.col(number).kind == "numeric":
                plan.intent, plan.factor, plan.other = "compare", sides[0], None
                plan.target = column_target(catalog, df, number)
        split = re.search(r"(?:across|by|between|within)\s+(?:different |the )?(.+)$", plan.question, re.I)
        if split:
            cols = [h.column for h in column_hits(split.group(1), catalog)[0] if h.column in catalog.dimensions
                    and h.column not in pair]
            plan.stratify = cols[0] if cols else None
        if plan.stratify is None and re.search(r"\bgroups?\b|\bsegments?\b", plan.question, re.I) and _RX["interaction"].search(plan.question):
            plan.stratify = "*"
        return plan

    if intent in ("anomaly", "distribution") and plan.target is None and not any(h.column in catalog.dimensions for h in hits
                                                                                  if catalog.col(h.column).kind == "category"
                                                                                  and not plan.factor):
        return plan          # about the data as a whole
    if intent in ("anomaly", "distribution") and plan.target is None and plan.factor is None:
        return plan
    if intent in ("compare", "driver") and previous is None and (intent == "compare" or _COMPARE_WHO.search(plan.question)
                                                                  or _GROUPS_ASKED.search(plan.question)) \
            and not re.search(r"\bwhy\b|\bfactors?\b|\bdriv|\baffect|associated", plan.question, re.I):
        if _which_comparison(plan, df, catalog):
            return plan
        intent = plan.intent
    if not need_target():
        return plan

    if _money_total(plan, df, catalog):
        return _totals(plan, df, catalog, {h.column for h in hits})

    if intent == "compare":
        if plan.factor is None:
            numeric_factor = [h.column for h in hits if h.column in catalog.measures and h.column not in plan.target["columns"]]
            if numeric_factor:
                plan.intent, plan.other = "relationship", column_target(catalog, df, numeric_factor[0])
                return plan
            if re.search(r"\bgroups?\b", plan.question, re.I) and not re.search(r"\btwo groups\b|selected groups|these groups", plan.question, re.I):
                plan.intent = "driver"
                return plan
            if not dims:
                plan.unanswerable = "There is no grouping column in this dataset, so there are no groups to compare."
                return plan
            options = [(f"By {label(d)}", f"Is there a difference in {plan.target['label']} between {label(d)} groups?")
                       for d in dims[:6]]
            plan.clarification = {"reason": "Which groups should be compared? Name one of: " + ", ".join(dims[:8]) + ". To "
                                            "relate a numeric column instead, name it as it is written in the dataset.",
                                  "options": _options(options)}
        return plan

    if intent == "controlled":
        if plan.factor is None:
            options = [(f"{label(d)}, controlling for the others",
                        f"Does the difference in {plan.target['label']} between {label(d)} groups remain after controlling for "
                        "other variables?") for d in dims[:6]]
            plan.clarification = {"reason": "Which groups' difference should be tested? Name one of: " + ", ".join(dims[:8]) + ".",
                                  "options": _options(options)}
            return plan
        if not plan.controls and plan.stratify:
            plan.controls = [plan.stratify]
        plan.stratify = None
        if not plan.controls:
            plan.controls = [d for d in dims if d != plan.factor and not any(f["column"] == d for f in plan.filters)][:6]
            plan.assumptions.append("No control was named, so each other grouping column is held fixed, one at a time and "
                                    "all together.")
        if not plan.controls:
            plan.unanswerable = "There is no third column to hold fixed."
        return plan

    if intent == "interaction":
        if plan.factor is None or plan.stratify is None:
            if plan.factor is not None:
                plan.stratify = "*"
            else:
                options = [(f"{label(a)} within {label(b)}",
                            f"Does the effect of {label(a)} on {plan.target['label']} depend on {label(b)}?")
                           for a in dims[:3] for b in dims[:3] if a != b]
                plan.clarification = {"reason": "Which factor's association should be compared across groups? Name two columns.",
                                      "options": _options(options)}
        return plan

    if intent == "contribution":
        t = plan.target
        if t["kind"] == "column" and not t.get("additive"):
            plan.intent = "rank"
            plan.assumptions.append(f"'{t['label']}' is a per-record level, so adding it up by segment gives no total; segments "
                                    "are ranked by their average instead.")
        elif t["kind"] == "column":
            t["agg"] = "sum"
        if not dims:
            plan.unanswerable = "There is no grouping column to split the total by."
        return plan

    if intent in ("rank", "segments") and not dims:
        plan.unanswerable = "There is no grouping column in this dataset, so there are no groups to rank."
        return plan

    if intent == "driver":
        usable = [c for c in catalog.measures + catalog.dimensions if c not in plan.target["columns"]]
        if not usable:
            plan.unanswerable = "There is no other column that could be associated with the outcome."
        return plan
    return plan
