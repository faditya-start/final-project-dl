from src.evaluate import bootstrap_diff, metrics


def test_metrics_and_bootstrap():
    y_true = [0, 1, 2, 0, 1, 2, 0, 2, 2, 1]
    pred_a = [0, 1, 2, 0, 1, 2, 0, 2, 2, 1]
    pred_b = [0, 0, 2, 0, 0, 2, 0, 2, 1, 1]

    m = metrics(y_true, pred_a)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert set(m["per_class"].keys()) == {"negative", "neutral", "positive"}
    assert len(m["confusion_matrix"]) == 3

    diff = bootstrap_diff(y_true, pred_a, pred_b, n=200, seed=0)
    assert diff["mean_diff"] > 0
    assert diff["ci95_low"] <= diff["mean_diff"] <= diff["ci95_high"]
