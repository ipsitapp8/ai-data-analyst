"""A change over time is located along a column of codes too (a region number, a channel code), read as the label it is."""
import numpy as np
import pandas as pd
import pytest

from app import column_scale
from app.inquiry import engine


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    days = pd.date_range("2024-01-01", "2024-02-29", freq="D")
    rows = []
    for d in days:
        for region in (1, 2, 3, 4):
            base = 100 + 10 * region
            if d >= pd.Timestamp("2024-02-01") and region == 3:
                base -= 60                                     # the whole fall is in region 3
            for _ in range(3):
                rows.append({"date": d, "region_code": region, "sales": base + rng.normal(0, 3)})
    return pd.DataFrame(rows)


def test_the_column_is_read_as_codes():
    assert column_scale.classify(frame(), "region_code").kind == "code"


def test_the_fall_is_located_in_the_coded_region(client):
    from platform_helpers import workspace
    from test_inquiry_api import finished
    ws = workspace(client, frame().to_csv(index=False).encode(), "regions.csv")
    out = finished(client, ws, "Why did sales fall last month?")
    report = out["report"]
    text = " ".join(str(report.get(k) or "") for k in ("headline", "summary"))
    assert "region_code = 3" in text and "99%" in text, text[:500]
