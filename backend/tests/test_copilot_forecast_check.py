"""The Copilot's forecast of a series with a known shape lands where that shape goes, and says how it was chosen and tested."""
import numpy as np
import pandas as pd
from platform_helpers import workspace


def test_a_linear_series_is_continued_and_the_method_is_tested_on_past_data(client):
    months = pd.date_range(end=pd.Timestamp.today().normalize().replace(day=1) - pd.offsets.MonthBegin(1), periods=36, freq="MS")
    rng = np.random.default_rng(5)
    revenue = 1000 + 25 * np.arange(36) + rng.normal(0, 10, 36)
    df = pd.DataFrame({"month": months.strftime("%Y-%m-%d"), "revenue": revenue.round(2)})
    ws = workspace(client, df.to_csv(index=False).encode(), "monthly.csv")
    r = client.post("/api/analyst/ask", json={"dataset_id": ws["ds"], "message": "Forecast revenue for the next 3 months",
                                              "use_model": False}, headers=ws["h"])
    assert r.status_code == 200, r.text
    out = r.json()
    text = out["answer"]
    print("FORECAST:", text[:1500].replace("\n"," | "), "| plan:", out.get("plan"))
    slope, intercept = np.polyfit(np.arange(36), revenue, 1)
    import re
    for step in (36, 37, 38):                                 # the three months after the records
        want = intercept + slope * step
        assert f"{want:,.2f}" in text.replace("**", ""), (step, want, text[:700])
    assert "3 months ahead" in text and re.search(r"held back|out.of.sample|naive", text, re.I), text[:700]
