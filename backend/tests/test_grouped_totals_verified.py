"""A per-group total, average or count the Copilot gives is recomputed with plain pandas before it is called verified,
and a wrong figure is caught (never labelled verified)."""
import numpy as np
import pandas as pd
import pytest
from platform_helpers import workspace

from app.analyst import verify

rng = np.random.default_rng(21)
N = 240
DF = pd.DataFrame({"region": rng.choice(["north", "south", "east", "west"], N), "channel": rng.choice(["web", "shop"], N),
                   "revenue": rng.gamma(2, 80, N).round(2), "units": rng.integers(1, 9, N)})
DF.loc[:9, "revenue"] = np.nan
DF.loc[10, "region"] = None


def ask(client, ws, q):
    r = client.post("/api/analyst/ask", json={"dataset_id": ws["ds"], "message": q, "use_model": False}, headers=ws["h"])
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.parametrize("q,how", [("Total revenue by region", "sum"), ("Average revenue by region", "mean"),
                                   ("How many records by channel", "size")])
def test_per_group_figures_match_pandas_and_are_independently_verified(client, q, how):
    ws = workspace(client, DF.to_csv(index=False).encode(), "g.csv")
    out = ask(client, ws, q)
    text = out["answer"].replace("**", "").replace(",", "")
    by = "channel" if "channel" in q else "region"
    series = DF.groupby(by).size() if how == "size" else getattr(DF.groupby(by).revenue, how)()
    for k, v in series.items():
        assert f"{v:.2f}" in text or f"{v:.0f}" in text, (q, k, v, text[:500])
    checks = out["verification"]
    assert checks and all(c["ok"] for c in checks), checks
    assert any(c["check"].startswith("independent recomputation") for c in checks), checks
    assert "not independently verified" not in str(out)


def test_a_wrong_group_figure_is_caught_by_the_check():
    call = {"tool": "compute_metric", "result": {"aggregation": "sum", "column": "revenue", "group_by": "region",
            "groups_total": 4, "groups": [{"group": "north", "value": 1.0, "rows": 5}]}}
    status, checks = verify._direct_check(call, DF, None)
    assert status == "failed" and not checks[0]["ok"]
