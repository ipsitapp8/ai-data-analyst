"""Price, volume and mix of a change in revenue, checked against arithmetic done here from the rows."""
import pandas as pd
from platform_helpers import workspace
from test_inquiry_api import finished


def frame() -> pd.DataFrame:
    rows = []
    for month, days in (("2024-01", 31), ("2024-02", 29)):
        for product, (price, units) in {"A": (10, 100), "B": (20, 50)}.items():
            for d in range(1, days + 1):
                later = month == "2024-02"
                p = price * (1.2 if later and product == "A" else 1)          # A is dearer by 20% in February
                q = units * (0.7 if later and product == "B" else 1)          # B sells 30% fewer a day in February
                rows.append({"date": f"{month}-{d:02d}", "product": product, "units": q, "unit_price": p, "revenue": q * p})
    return pd.DataFrame(rows)


def expected(df: pd.DataFrame) -> dict:
    a, b = df[df.date < "2024-02"], df[df.date >= "2024-02"]
    qa, qb = a.groupby("product").units.sum(), b.groupby("product").units.sum()
    ra, rb = a.groupby("product").revenue.sum(), b.groupby("product").revenue.sum()
    pa, pb = ra / qa, rb / qb
    price = float(((pb - pa) * qb).sum())
    volume = float(((qb - qa) * pa).sum())
    mix = volume - float((qb.sum() - qa.sum()) * ra.sum() / qa.sum())
    return {"price": price, "volume": volume, "mix": mix}


def test_price_volume_and_mix_are_the_arithmetic_of_the_rows(client):
    df = frame()
    want = expected(df)
    ws = workspace(client, df.to_csv(index=False).encode(), "pv.csv")
    text = finished(client, ws, "Was the change in revenue last month caused by price or volume?")["report"]["summary"]
    fmt = lambda v: f"{v:,.0f}"  # noqa: E731
    assert f"Price effect {fmt(want['price'])}, volume effect {fmt(want['volume'])}" in text, (want, text)
    assert f"change in the mix of product: {fmt(want['mix'])}" in text, (want, text)
    assert "includes the effect of the extra days" in text
