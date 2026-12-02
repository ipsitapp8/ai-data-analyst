"""The Copilot's revenue for a file that records none is the same calculation as everywhere else (quantity x unit price, less
any discount): a total, a ranking by group, recomputed here with pandas."""
import pytest
from platform_helpers import workspace

import test_calculated_metric_reuse as reuse


@pytest.fixture(scope="module")
def frame():
    return reuse.lines()


def ask(client, ws, message):
    r = client.post("/api/analyst/ask", json={"dataset_id": ws["ds"], "message": message, "use_model": False}, headers=ws["h"])
    assert r.status_code == 200, r.text
    return r.json()


def test_the_total_revenue_is_the_shared_calculation(client, frame):
    ws = workspace(client, frame.to_csv(index=False).encode(), "lines.csv")
    expected = float((frame["Quantity"] * frame["UnitPrice"] * (1 - frame["Discount"].fillna(0))).sum())
    out = ask(client, ws, "What is the total revenue?")
    text = str(out)
    print("COPILOT:", text[:600])
    assert f"{expected:,.2f}" in text or f"{expected:,.0f}" in text, (expected, text[:400])


def test_the_ranking_by_group_is_the_shared_calculation(client, frame):
    ws = workspace(client, frame.to_csv(index=False).encode(), "lines.csv")
    column = next(c for c in frame.columns if frame[c].dtype == object and 2 <= frame[c].nunique() <= 12)
    revenue = frame["Quantity"] * frame["UnitPrice"] * (1 - frame["Discount"].fillna(0))
    top = revenue.groupby(frame[column]).sum().sort_values(ascending=False)
    out = ask(client, ws, f"Which {column} has the highest revenue?")
    text = out["answer"]
    assert str(top.index[0]) in text and f"{top.iloc[0]:,.2f}" in text.replace("**", ""), (top.head(2), text[:500])


def test_the_copilot_does_not_average_a_code(client):
    import pandas as pd
    frame = pd.DataFrame({"Reason for absence": [1, 7, 13, 19, 23, 26, 28, 1, 7, 13] * 12, "Hours": range(120),
                          "Seasons": [1, 2, 3, 4] * 30})
    ws = workspace(client, frame.to_csv(index=False).encode(), "absence.csv")
    for question in ("What is the average Reason for absence?", "What is the average Seasons?"):
        text = ask(client, ws, question)["answer"]
        assert "average of" not in text.lower() or "code" in text.lower(), text[:400]
        assert f"{frame['Reason for absence'].mean():.2f}" not in text and "2.50" not in text, text[:400]


def test_the_copilot_averages_revenue_per_customer_not_per_record(client):
    import pandas as pd
    rows = [("o1", "a", 30.0), ("o2", "a", 20.0), ("o3", "b", 40.0), ("o4", "c", 10.0), ("o5", "c", 50.0), ("o6", "c", 30.0), ("o7", "d", 70.0)]
    df = pd.DataFrame(rows, columns=["order_id", "customer_id", "revenue"])
    ws = workspace(client, df.to_csv(index=False).encode(), "orders.csv")
    per_customer = float(df.groupby("customer_id").revenue.sum().mean())
    out = ask(client, ws, "What is the average revenue per customer?")["answer"].replace("**", "").replace(",", "")
    print("COPILOT:", out[:500])
    assert f"{per_customer:g}" in out or f"{per_customer:.2f}" in out, (per_customer, out[:500])
    assert "35.71" not in out.split("per record")[0]


@pytest.mark.parametrize("question", ["Which customer generates the most revenue?", "How much does each customer spend?",
                                      "Compare customer spending", "Which customers contribute the most revenue?"])
def test_the_copilot_lists_each_customers_total_not_their_average_order(client, question):
    import pandas as pd
    rows = [("o1", "a", 30.0), ("o2", "a", 20.0), ("o3", "b", 40.0), ("o4", "c", 10.0), ("o5", "c", 50.0), ("o6", "c", 30.0), ("o7", "d", 70.0)]
    df = pd.DataFrame(rows, columns=["order_id", "customer_id", "revenue"])
    ws = workspace(client, df.to_csv(index=False).encode(), "orders.csv")
    totals = df.groupby("customer_id").revenue.sum()
    text = ask(client, ws, question)["answer"]
    for customer, total in totals.items():
        assert f"| {customer} | {total:.2f} |" in text, (customer, total, text[:500])


def test_the_copilot_average_order_value_is_the_total_over_the_orders(client):
    import pandas as pd
    df = pd.DataFrame([("o1", "a", 30.0), ("o1", "a", 20.0), ("o2", "b", 40.0), ("o3", "c", 10.0)], columns=["order_id", "customer_id", "revenue"])
    ws = workspace(client, df.to_csv(index=False).encode(), "lines.csv")
    out = ask(client, ws, "What is the average order value?")
    expected = df.revenue.sum() / df.order_id.nunique()           # an order is its lines added up: 100 / 3
    assert f"{expected:.2f}" in out["answer"], out["answer"][:400]
    assert out.get("verify_status") == "verified"
