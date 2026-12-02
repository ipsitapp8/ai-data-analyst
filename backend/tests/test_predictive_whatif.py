import pandas as pd

from app.analyst import ml


def test_predictive_what_if_uses_only_the_user_selected_predictors():
    n = 120
    df = pd.DataFrame({
        "attendance": [float((i * 17) % 101) for i in range(n)],
        "marks": [float((i * 13) % 101) for i in range(n)],
        "result": ["Pass" if (i * 17) % 101 >= 60 else "Fail" for i in range(n)],
    })
    trained = ml.train(df, "result", task="classification", features=["attendance"])
    assert trained["task"] == "classification"
    assert trained["features"] == ["attendance"]
    assert trained["feature_selection"] == "explicit"
    predicted = ml.predict(trained, [{"attendance": 85}])
    assert predicted[0]["input"] == {"attendance": 85}
    assert set(predicted[0]["probabilities"]) == {"Pass", "Fail"}
