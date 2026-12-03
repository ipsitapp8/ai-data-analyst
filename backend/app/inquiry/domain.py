"""Which subject a dataset appears to be about, read from its column names (and a few of its values).

The answer guides vocabulary and examples; it never changes a calculation, and it never forces a choice: a table
whose names point nowhere is "unknown", and one that points two ways is "mixed". Every label comes with the columns
that suggested it, so a user can see why.
"""
from __future__ import annotations

import re

import pandas as pd

# Words in a column name that point to a subject. 2 = hardly means anything else; 1 = suggestive on its own.
_CUES: dict[str, dict[str, int]] = {
    "travel": {"flight": 2, "airline": 2, "airport": 2, "pax": 2, "passenger": 2, "hotel": 2, "occupancy": 1, "adr": 2,
               "booking": 1, "route": 1, "guest": 1, "room": 1, "night": 1, "destination": 2, "tourist": 2, "trip": 1,
               "fare": 1, "departure": 2, "arrival": 1, "delay": 1, "cancelled": 1},
    "education": {"student": 2, "school": 2, "grade": 1, "exam": 2, "attendance": 1, "teacher": 2, "course": 1, "gpa": 2,
                  "study": 1, "studytime": 2, "marks": 1, "g1": 1, "g2": 1, "g3": 1, "semester": 2, "pupil": 2,
                  "enrolment": 2, "enrollment": 2, "schoolsup": 2, "lunch": 1, "reading": 1, "writing": 1, "math": 1},
    "stock": {"ticker": 2, "symbol": 1, "open": 1, "high": 1, "low": 1, "close": 2, "volume": 1, "dividend": 2,
              "adj": 1, "ohlc": 2, "portfolio": 2, "shares": 1, "nav": 1, "vwap": 2, "pnl": 1},
    "finance": {"expense": 2, "budget": 2, "profit": 1, "cash": 1, "ledger": 2, "invoice": 1, "loan": 2, "credit": 1,
                "default": 2, "balance": 1, "bal": 1, "bill": 1, "interest": 1, "asset": 1, "liability": 2, "income": 1,
                "spend": 1, "cost": 1, "margin": 1, "debt": 2, "payment": 1, "limit": 1, "account": 1},
    "business": {"employee": 2, "department": 1, "absenteeism": 2, "absence": 2, "productivity": 2, "ticket": 1,
                 "handle": 1, "advisor": 1, "team": 1, "headcount": 2, "salary": 1, "tenure": 1, "machine": 2,
                 "failure": 1, "downtime": 2, "defect": 2, "torque": 2, "rpm": 2, "churn": 1, "campaign": 1,
                 "shift": 1, "warehouse": 1, "parcel": 1, "sprint": 2, "company": 1, "workload": 2},
    "sales": {"sale": 2, "revenue": 1, "order": 1, "product": 1, "customer": 1, "quantity": 1, "unitprice": 2,
              "price": 1, "discount": 1, "invoice": 1, "stockcode": 2, "sku": 2, "store": 1, "conversion": 1,
              "lead": 1, "basket": 2, "region": 1, "channel": 1, "gmv": 2, "mrr": 1},
    "health": {"patient": 2, "diagnosis": 2, "diag": 2, "hospital": 2, "readmitted": 2, "medication": 2, "clinic": 2,
               "admission": 1, "discharge": 1, "bmi": 1, "blood": 2, "glucose": 2, "insulin": 2, "disease": 2,
               "symptom": 2, "treatment": 1, "doctor": 2, "encounter": 1, "a1c": 2, "wait": 1, "lab": 1},
    "agriculture": {"crop": 2, "yield": 2, "rainfall": 2, "fertiliser": 2, "fertilizer": 2, "pesticide": 2, "soil": 2,
                    "irrigation": 2, "harvest": 2, "farm": 2, "hectare": 2, "ha": 1, "sowing": 2, "livestock": 2,
                    "production": 1, "area": 1, "kharif": 2, "rabi": 2, "temperature": 1},
}
LABELS = {"travel": "Travel", "education": "Education", "stock": "Stock market", "finance": "Finance",
          "business": "Business operations", "sales": "Sales", "health": "Health", "agriculture": "Agriculture",
          "mixed": "Mixed", "unknown": "Unknown"}
MIN_SCORE = 4          # below this, one or two common words are not evidence of a subject
LEAD = 1.35            # the first subject must be this far ahead of the second to be named alone


def _name_words(name: str) -> set[str]:
    from app.inquiry.catalog import tokens
    words = tokens(name)
    joined = re.sub(r"[^a-z0-9]", "", str(name).lower())
    return set(words) | {joined}


def detect(df: pd.DataFrame) -> dict:
    """{"domain", "label", "confidence": "high"|"medium"|"low", "evidence": [column names], "also": [...]}."""
    scores: dict[str, int] = {d: 0 for d in _CUES}
    evidence: dict[str, list[str]] = {d: [] for d in _CUES}
    seen: dict[str, set[str]] = {d: set() for d in _CUES}
    for column in df.columns:
        words = _name_words(column)
        # a few repeated labels also say what the records are (crop seasons, ticker symbols are not read as such)
        s = df[column]
        if s.dtype == object and 1 < s.head(2000).nunique() <= 12:
            words |= {str(v).strip().lower() for v in s.head(2000).dropna().unique() if str(v).strip().lower() in
                      ("kharif", "rabi")}
        for domain, cues in _CUES.items():
            found = words & set(cues)
            new = found - seen[domain]
            if new:
                scores[domain] += max(cues[w] for w in new)
                seen[domain] |= new
                evidence[domain].append(str(column))
    if {"open", "high", "low", "close"} <= {w for c in df.columns for w in _name_words(c)}:
        scores["stock"] += 5
    ranked = sorted(scores, key=lambda d: -scores[d])
    first, second = ranked[0], ranked[1]
    if scores[first] < MIN_SCORE:
        return {"domain": "unknown", "label": LABELS["unknown"], "confidence": "low", "evidence": evidence[first][:6],
                "also": []}
    close = scores[second] >= MIN_SCORE and scores[first] < LEAD * scores[second]
    if close:
        also = [LABELS[d] for d in ranked[:3] if scores[d] >= MIN_SCORE and scores[first] < LEAD * scores[d]]
        shared = list(dict.fromkeys(evidence[first] + evidence[second]))[:6]
        return {"domain": "mixed", "label": LABELS["mixed"] + ": " + " / ".join(also), "confidence": "low",
                "evidence": shared, "also": also}
    confidence = "high" if scores[first] >= 2 * MIN_SCORE and scores[first] >= 2 * max(1, scores[second]) else "medium"
    return {"domain": first, "label": LABELS[first], "confidence": confidence, "evidence": evidence[first][:6], "also": []}
