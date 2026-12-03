import pandas as pd

from app.analyst import compound, deliverables


def test_statistic_word_is_not_mistaken_for_a_column():
    df = pd.DataFrame({"Revenue": [10.0, 20.0, 30.0], "Variance": [1.0, 2.0, 3.0]})
    ds = deliverables.extract("Find the variance of Revenue", df)
    assert len(ds) == 1
    assert ds[0].kind == "stat" and ds[0].stat == "var"
    assert ds[0].measures == ["Revenue"]


def test_numbered_category_matches_only_the_exact_named_measure():
    df = pd.DataFrame({"Category 1": [1.2, 2.3, 3.4], "Category 2": [4.5, 5.6, 6.7]})
    prof = {"measures": ["Category 1", "Category 2"]}
    assert deliverables.measures_in("variance of Category 1", df, prof) == ["Category 1"]


def test_shared_normalized_prefix_does_not_expand_to_all_columns():
    columns = [f"Normalized {i}" for i in range(52)]
    df = pd.DataFrame({c: [float(i), float(i + 1), float(i + 2)] for i, c in enumerate(columns)})
    prof = {"measures": columns}
    assert deliverables.measures_in("average normalized sales", df, prof) == []


def test_ambiguous_statistic_does_not_default_to_every_numeric_column():
    df = pd.DataFrame({"revenue": [10.0, 20.0, 30.0], "profit": [2.0, 4.0, 8.0],
                       "cost": [8.0, 16.0, 22.0]})
    ds = deliverables.extract("Find the variance", df)
    assert len(ds) == 1
    assert ds[0].measures == []
    assert "Which numeric column" in (ds[0].detail or "")


def test_compound_answer_preserves_exact_measure_for_each_task():
    df = pd.DataFrame({"Revenue": [10.0, 20.0, 30.0], "Variance": [1.0, 2.0, 3.0],
                       "Profit": [2.0, 4.0, 8.0], "Region": ["A", "B", "C"]})
    q = "Find the variance of Revenue and average Profit"
    ds = deliverables.extract(q, df)
    assert [d.measures for d in ds] == [["Revenue"], ["Profit"]]
    out = compound.answer(q, ds, df)
    assert out["incomplete"] == []
    assert "Variance of Revenue" in out["answer"]
    assert "Average of Profit" in out["answer"]
