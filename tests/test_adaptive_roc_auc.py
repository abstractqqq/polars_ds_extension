"""Exercise exact adaptive bins through the public expressions and host engines."""

import numpy as np
import polars as pl
import polars_ds as pds
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


@pytest.mark.parametrize(
    "n,cardinality", [(64, 8), (512, 16), (8192, 4096), (8192, 16), (100_000, 100_000)]
)
@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_adaptive_metrics_match_sklearn(n, cardinality, dtype):
    rng = np.random.default_rng(174)
    scores = rng.integers(0, cardinality, n) / cardinality
    labels = np.arange(n, dtype=np.uint32) % 2
    df = pl.DataFrame({"label": labels, "score": scores}).with_columns(pl.col("score").cast(dtype))
    scores = df["score"].to_numpy()
    auc = roc_auc_score(labels, scores)
    assert df.select(pds.query_roc_auc("label", "score")).item() == pytest.approx(auc)
    metrics = (
        df.select(pds.query_binary_metrics("label", "score").alias("m"))
        .unnest("m")
        .row(0, named=True)
    )
    assert metrics["roc_auc"] == pytest.approx(auc)
    assert metrics["avg_precision"] == pytest.approx(average_precision_score(labels, scores))
    selected = scores >= 0.5
    precision = labels[selected].sum() / selected.sum()
    recall = labels[selected].sum() / labels.sum()
    assert metrics["precision"] == pytest.approx(precision)
    assert metrics["recall"] == pytest.approx(recall)
    assert metrics["f"] == pytest.approx(2 * precision * recall / (precision + recall))
    result = df.select(pds.query_tpr_fpr("label", "score").alias("r")).unnest("r")
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    np.testing.assert_allclose(result["threshold"], thresholds[::-1])
    np.testing.assert_allclose(result["tpr"], tpr[::-1])
    np.testing.assert_allclose(result["fpr"], fpr[::-1])


@pytest.mark.parametrize("engine", ["auto", "streaming", "in-memory"])
def test_adaptive_groups_and_misaligned_chunks(engine):
    labels = pl.concat([pl.Series([0, 1] * 17), pl.Series([0, 1] * 47)], rechunk=False)
    scores = pl.concat([pl.Series([0.0, 0.5] * 11), pl.Series([0.0, 0.5] * 53)], rechunk=False)
    df = pl.DataFrame({"label": labels, "score": scores, "group": np.arange(128) // 32})
    assert df["label"].n_chunks() == df["score"].n_chunks() == 2
    assert df.select(pds.query_roc_auc("label", "score")).item() == 1.0
    result = (
        df.lazy()
        .group_by("group")
        .agg(
            pds.query_roc_auc("label", "score").alias("auc"),
            pds.query_binary_metrics("label", "score").alias("m"),
        )
        .collect(engine=engine)
    )
    assert result["auc"].to_list() == [1.0] * 4
    assert result.unnest("m")["roc_auc"].to_list() == [1.0] * 4


def test_score_identity_and_late_fallback():
    df = pl.DataFrame({"label": [0, 1, 0, 1], "score": [-np.inf, -0.0, 0.0, np.inf]})
    assert df.select(pds.query_roc_auc("label", "score")).item() == 0.875
    close = pl.DataFrame({"label": [0, 1], "score": [0.5, np.nextafter(0.5, 1.0)]})
    assert close.select(pds.query_roc_auc("label", "score")).item() == 1.0
    scores = np.r_[np.zeros(5000), np.arange(1, 1001)]
    labels = (np.arange(6000) % 3 == 0).astype(np.uint32)
    late = pl.DataFrame({"label": labels, "score": scores})
    assert late.select(pds.query_roc_auc("label", "score")).item() == pytest.approx(
        roc_auc_score(labels, scores)
    )
    # Combined metrics accepts integer scores; adjacent large integers must stay distinct.
    integers = pl.DataFrame({"label": [0, 1, 0, 1], "score": [2**53 + i for i in range(4)]})
    assert (
        integers.select(pds.query_binary_metrics("label", "score").alias("m"))
        .unnest("m")["roc_auc"]
        .item()
        == 0.75
    )


@pytest.mark.parametrize("labels", [[], [0, 0], [1, 1]])
def test_degenerate_auc_remains_nan(labels):
    df = pl.DataFrame(
        {
            "label": pl.Series(labels, dtype=pl.UInt32),
            "score": pl.Series([0.5] * len(labels), dtype=pl.Float64),
        }
    )
    assert np.isnan(df.select(pds.query_roc_auc("label", "score")).item())


@pytest.mark.parametrize(
    "expression", [pds.query_roc_auc, pds.query_tpr_fpr, pds.query_binary_metrics]
)
@pytest.mark.parametrize(
    "labels,scores,message", [([0, 1], [np.nan, 0.5], "NaN"), ([0, 2], [0.1, 0.9], "binary")]
)
def test_invalid_scores_and_labels_raise(expression, labels, scores, message):
    with pytest.raises(pl.exceptions.ComputeError, match=message):
        pl.DataFrame({"label": labels, "score": scores}).select(expression("label", "score"))


@pytest.mark.parametrize(
    "expression", [pds.query_roc_auc, pds.query_tpr_fpr, pds.query_binary_metrics]
)
@pytest.mark.parametrize("column", ["label", "score"])
def test_null_inputs_raise(expression, column):
    data = {"label": [0, 1, 0], "score": [0.1, 0.9, 0.3]}
    data[column][0] = None
    with pytest.raises(pl.exceptions.ComputeError, match="null"):
        pl.DataFrame(data).select(expression("label", "score"))


def test_no_positive_shortcut_preserves_undefined_outputs():
    # The existing shortcut precedes score validation for all three expressions.
    df = pl.DataFrame({"label": [0, 0], "score": [np.nan, 0.5]})
    assert np.isnan(df.select(pds.query_roc_auc("label", "score")).item())
    curve = df.select(pds.query_tpr_fpr("label", "score").alias("m")).unnest("m")
    assert curve.height == 1
    assert all(np.isnan(value) for value in curve.row(0))
    metrics = df.select(pds.query_binary_metrics("label", "score").alias("m")).unnest("m")
    assert all(np.isnan(value) for value in metrics.row(0))


@pytest.mark.parametrize("threshold", [-np.inf, 0.0, 0.5, 0.75, 1.0, 1.5, np.inf])
@pytest.mark.parametrize("n", [4, 8192])
def test_direct_metrics_cutoffs_and_no_predictions(threshold, n):
    scores = np.resize([0.0, 0.5, 0.5, 1.0], n)
    labels = np.resize([0, 1, 0, 1], n)
    df = pl.DataFrame({"label": labels, "score": scores})
    metrics = (
        df.select(pds.query_binary_metrics("label", "score", threshold).alias("m"))
        .unnest("m")
        .row(0, named=True)
    )
    selected = scores >= threshold
    positive = labels[selected].sum()
    precision = positive / selected.sum() if selected.any() else 0.0
    recall = positive / labels.sum()
    assert metrics["precision"] == pytest.approx(precision)
    assert metrics["recall"] == pytest.approx(recall)
    if precision + recall == 0:
        assert np.isnan(metrics["f"])
    else:
        assert metrics["f"] == pytest.approx(2 * precision * recall / (precision + recall))
    assert metrics["roc_auc"] == pytest.approx(roc_auc_score(labels, scores))
    assert metrics["avg_precision"] == pytest.approx(average_precision_score(labels, scores))


def test_direct_outputs_preserve_single_class_and_infinite_thresholds():
    positive = pl.DataFrame({"label": [1, 1], "score": [0.1, 0.9]})
    metrics = (
        positive.select(pds.query_binary_metrics("label", "score").alias("m"))
        .unnest("m")
        .row(0, named=True)
    )
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5
    assert metrics["avg_precision"] == 1.0
    assert np.isnan(metrics["roc_auc"])
    curve = positive.select(pds.query_tpr_fpr("label", "score").alias("r")).unnest("r")
    assert curve["threshold"].to_list() == [0.1, 0.9, np.inf]
    assert curve["tpr"].to_list() == [1.0, 0.5, 0.0]
    assert curve["fpr"].is_nan().all()
    infinite = pl.DataFrame({"label": [0, 1], "score": [0.0, np.inf]})
    metrics = (
        infinite.select(pds.query_binary_metrics("label", "score", np.inf).alias("m"))
        .unnest("m")
        .row(0, named=True)
    )
    # Preserve the pre-existing terminal +inf zero-count convention.
    assert metrics["precision"] == metrics["recall"] == 0.0
    assert np.isnan(metrics["f"])
    assert metrics["roc_auc"] == metrics["avg_precision"] == 1.0
    curve = infinite.select(pds.query_tpr_fpr("label", "score").alias("r")).unnest("r")
    assert curve["threshold"].to_list() == [0.0, np.inf, np.inf]
    assert curve["tpr"].to_list() == [1.0, 1.0, 0.0]
    assert curve["fpr"].to_list() == [1.0, 0.0, 0.0]


def test_direct_metrics_reject_nan_threshold():
    df = pl.DataFrame({"label": [0, 1], "score": [0.1, 0.9]})
    with pytest.raises(pl.exceptions.ComputeError, match="threshold.*NaN"):
        df.select(pds.query_binary_metrics("label", "score", np.nan))
