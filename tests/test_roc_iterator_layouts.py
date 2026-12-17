"""Exercise contiguous views and independently chunked ROC inputs."""

import numpy as np
import polars as pl
import polars_ds as pds
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


@pytest.mark.parametrize(
    "layout", ["single", "offset", "scores_chunked", "labels_chunked", "misaligned"]
)
def test_roc_iterator_layouts(layout):
    rng = np.random.default_rng(923)
    scores = rng.integers(0, 16, 8192) / 16
    labels = np.arange(8192, dtype=np.uint32) % 2
    s = pl.Series("score", scores)
    y = pl.Series("label", labels)
    if layout == "offset":
        s = pl.Series("score", [None, *scores, None], dtype=pl.Float64).slice(1, len(scores))
        y = pl.Series("label", [None, *labels, None], dtype=pl.UInt32).slice(1, len(labels))
    if layout in ["scores_chunked", "misaligned"]:
        s = pl.concat([s.head(37), s.slice(37)], rechunk=False)
    if layout in ["labels_chunked", "misaligned"]:
        y = pl.concat([y.head(211), y.slice(211)], rechunk=False)
    df = pl.DataFrame([s, y])
    assert df["score"].n_chunks() == (2 if layout in ["scores_chunked", "misaligned"] else 1)
    assert df["label"].n_chunks() == (2 if layout in ["labels_chunked", "misaligned"] else 1)
    assert df.select(pds.query_roc_auc("label", "score")).item() == pytest.approx(
        roc_auc_score(labels, scores)
    )
    metrics = (
        df.select(pds.query_binary_metrics("label", "score").alias("m"))
        .unnest("m")
        .row(0, named=True)
    )
    assert metrics["roc_auc"] == pytest.approx(roc_auc_score(labels, scores))
    assert metrics["avg_precision"] == pytest.approx(average_precision_score(labels, scores))
    out = df.select(pds.query_tpr_fpr("label", "score").alias("r")).unnest("r")
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    np.testing.assert_array_equal(out["threshold"], thresholds[::-1])
    np.testing.assert_allclose(out["fpr"], fpr[::-1])
    np.testing.assert_allclose(out["tpr"], tpr[::-1])
