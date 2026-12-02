from __future__ import annotations
import pandas as pd
import pytest
from app.analyst import planner, ml
from app import scenario_service

def test_variance_of_explicit_unfamiliar_numeric_column_is_grounded():
    df = pd.DataFrame({"patient_id": range(1, 21), "total_bill": [float(x) for x in range(20, 40)], "age": [float(x * 2) for x in range(20)]})
    plan = planner.rule_plan("Find the variance of total_bill", df, {})
    assert plan["type"] == "tools" and plan["calls"][0]["args"]["column"] == "total_bill"

def test_predict_pass_fail_using_only_attendance_resolves_target_and_feature():
    df = pd.DataFrame({"student_id": range(40), "attendance": [float(x % 100) for x in range(40)], "marks": [float((x * 7) % 100) for x in range(40)], "result": ["Pass" if x % 3 else "Fail" for x in range(40)]})
    plan = planner.rule_plan("Predict whether a student will pass or fail based entirely on attendance", df, {})
    assert plan["type"] == "tools"
    assert plan["calls"][0]["args"]["target"] == "result"
    assert plan["calls"][0]["args"]["features"] == ["attendance"]

def test_explicit_predictor_is_not_silently_replaced():
    df = pd.DataFrame({"customer_id": range(40), "tenure_months": [x % 12 for x in range(40)], "churn": ["yes" if x % 2 else "no" for x in range(40)]})
    with pytest.raises(ml.Unsuitable, match="will not add other columns as substitutes"):
        ml.train(df, "churn", task="classification", features=["customer_id"])

def test_dataset_what_if_changes_only_selected_column_and_recomputes_grouped_metric():
    df = pd.DataFrame({"department": ["A", "A", "B", "B"], "loss": [10.0, 20.0, 5.0, 15.0], "headcount": [1, 2, 3, 4]})
    out = scenario_service.dataset_change(df, "loss", -10, aggregation="sum", group_by="department")
    rows = {r["group"]: r for r in out["groups"]}
    assert rows["A"]["baseline"] == pytest.approx(30) and rows["A"]["scenario"] == pytest.approx(27)
    assert rows["B"]["baseline"] == pytest.approx(20) and rows["B"]["scenario"] == pytest.approx(18)

def test_dataset_what_if_refuses_non_numeric_and_unknown_columns():
    df = pd.DataFrame({"status": ["open", "closed"], "amount": [1.0, 2.0]})
    with pytest.raises(Exception, match="existing numeric"):
        scenario_service.dataset_change(df, "status", 10)
    with pytest.raises(Exception, match="not a column"):
        scenario_service.dataset_change(df, "missing", 10)
