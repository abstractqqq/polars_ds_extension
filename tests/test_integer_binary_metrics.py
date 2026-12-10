"""Exact integer score bins and cutoffs through the combined metrics API."""

import math
from collections import defaultdict

import numpy as np
import polars as pl
import polars_ds as pds
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score


# Signed Int8/Int16 are not enabled in the existing native FFI build.
DTYPES = ["Int32", "Int64", "Int128", "UInt8", "UInt16", "UInt32", "UInt64"]


def dtype_or_skip(name):
    if not hasattr(pl, name):
        pytest.skip(f"{name} is unavailable in this Polars version")
    return getattr(pl, name)


def exact_reference(labels, scores, threshold):
    if not sum(labels):
        return [math.nan] * 5
    bins = defaultdict(lambda: [0, 0])
    for label, score in zip(labels, scores):
        bins[score][label] += 1
    positives = sum(labels)
    negatives = len(labels) - positives
    tp = fp = 0
    ap = 0.0
    for score in sorted(bins, reverse=True):
        negative, positive = bins[score]
        tp += positive
        fp += negative
        ap += positive / positives * tp / (tp + fp)
    selected = [label for label, score in zip(labels, scores) if score >= float(threshold)]
    precision = sum(selected) / len(selected) if selected else 0.0
    recall = sum(selected) / positives
    f = 2 * precision * recall / (precision + recall) if precision + recall else math.nan
    # Independent pairwise wins, avoiding float coercion of the integer scores.
    wins = sum(
        (a > b) + 0.5 * (a == b)
        for a, la in zip(scores, labels)
        if la
        for b, lb in zip(scores, labels)
        if not lb
    )
    auc = wins / (positives * negatives) if negatives else math.nan
    return [precision, recall, f, ap, auc]


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [64, 8192])
def test_integer_metrics_dtypes_and_bins(engine, dtype, n):
    dtype = dtype_or_skip(dtype)
    rng = np.random.default_rng(713)
    scores = rng.integers(0, 16, n)
    labels = np.arange(n, dtype=np.uint32) % 3 == 0
    df = pl.DataFrame({"actual": labels, "score": scores}).with_columns(pl.col("score").cast(dtype))
    df = pl.concat([df.head(17), df.slice(17)], rechunk=False).slice(3)
    out = (
        df.lazy()
        .select(pds.query_binary_metrics("actual", "score", 7.5).alias("m"))
        .collect(engine=engine)
        .unnest("m")
        .row(0)
    )
    actual, predicted = labels[3:].astype(int), scores[3:]
    selected = predicted >= 7.5
    precision = actual[selected].sum() / selected.sum()
    recall = actual[selected].sum() / actual.sum()
    expected = [
        precision,
        recall,
        2 * precision * recall / (precision + recall),
        average_precision_score(actual, predicted),
        roc_auc_score(actual, predicted),
    ]
    np.testing.assert_allclose(out, expected, rtol=1e-12)


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
@pytest.mark.parametrize(
    "dtype,scores",
    [
        (
            "Int64",
            [
                -(2**63),
                -(2**63) + 1,
                -(2**53) - 1,
                -(2**53),
                2**53,
                2**53 + 1,
                2**63 - 2,
                2**63 - 1,
            ],
        ),
        ("UInt64", [0, 1, 2**53, 2**53 + 1, 2**63, 2**63 + 1, 2**64 - 2, 2**64 - 1]),
        (
            "Int128",
            [-(2**127), -(2**127) + 1, -(2**100), -1, 2**100, 2**100 + 1, 2**127 - 2, 2**127 - 1],
        ),
    ],
)
def test_integer_metrics_exact_large_keys_and_thresholds(engine, dtype, scores):
    dtype = dtype_or_skip(dtype)
    labels = [0, 1, 1, 0, 1, 0, 0, 1]
    df = pl.DataFrame({"actual": labels, "score": pl.Series(scores, dtype=dtype)})
    thresholds = [
        -math.inf,
        float(-(2**127)),
        np.nextafter(float(-(2**127)), math.inf),
        -0.5,
        0.5,
        float(2**53),
        float(2**63),
        float(2**100),
        np.nextafter(float(2**127), 0.0),
        float(2**127),
        math.inf,
    ]
    for threshold in thresholds:
        out = (
            df.lazy()
            .select(pds.query_binary_metrics("actual", "score", threshold).alias("m"))
            .collect(engine=engine)
            .unnest("m")
            .row(0)
        )
        np.testing.assert_allclose(
            out, exact_reference(labels, scores, threshold), rtol=1e-12, equal_nan=True
        )


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
def test_integer_metrics_late_sort_fallback_and_groups(engine):
    scores = np.r_[np.zeros(5000, dtype=np.int64), np.arange(1, 1001)]
    labels = (np.arange(6000) % 3 == 0).astype(np.uint32)
    df = pl.DataFrame({"actual": labels, "score": scores, "g": np.arange(6000) // 3000})
    out = (
        df.lazy()
        .select(pds.query_binary_metrics("actual", "score", 100.5).alias("m"))
        .collect(engine=engine)
        .unnest("m")
    )
    assert out["roc_auc"][0] == pytest.approx(roc_auc_score(labels, scores))
    assert out["avg_precision"][0] == pytest.approx(average_precision_score(labels, scores))
    groups = (
        df.lazy()
        .group_by("g")
        .agg(pds.query_binary_metrics("actual", "score", 100.5).alias("m"))
        .collect(engine=engine)
        .sort("g")
        .unnest("m")
    )
    for g in [0, 1]:
        rows = df.filter(pl.col("g") == g)
        expected_auc = roc_auc_score(rows["actual"].to_numpy(), rows["score"].to_numpy())
        expected_ap = average_precision_score(rows["actual"].to_numpy(), rows["score"].to_numpy())
        assert groups["roc_auc"][g] == pytest.approx(expected_auc)
        assert groups["avg_precision"][g] == pytest.approx(expected_ap)


@pytest.mark.parametrize("labels", [[], [0, 0], [1, 1]])
@pytest.mark.parametrize("threshold", [-math.inf, 0.5, math.inf])
def test_integer_metrics_degenerate_classes(labels, threshold):
    scores = [0, 1][: len(labels)]
    df = pl.DataFrame(
        {"actual": pl.Series(labels, dtype=pl.UInt32), "score": pl.Series(scores, dtype=pl.Int64)}
    )
    out = (
        df.select(pds.query_binary_metrics("actual", "score", threshold).alias("m"))
        .unnest("m")
        .row(0)
    )
    np.testing.assert_allclose(out, exact_reference(labels, scores, threshold), equal_nan=True)


@pytest.mark.parametrize(
    "labels,scores,threshold,error",
    [
        ([0, 1], [0, None], 0.5, "null"),
        ([None, 1], [0, 1], 0.5, "null"),
        ([0, 2], [0, 1], 0.5, "binary"),
        ([0, 1], [0, 1], math.nan, "threshold.*NaN"),
    ],
)
def test_integer_metrics_validate_inputs(labels, scores, threshold, error):
    df = pl.DataFrame(
        {"actual": pl.Series(labels, dtype=pl.UInt32), "score": pl.Series(scores, dtype=pl.Int64)}
    )
    with pytest.raises(pl.exceptions.ComputeError, match=error):
        df.select(pds.query_binary_metrics("actual", "score", threshold))


def test_integer_metrics_no_positive_shortcut_is_preserved():
    df = pl.DataFrame({"actual": [0, 0], "score": pl.Series([None, 1], dtype=pl.Int64)})
    result = df.select(pds.query_binary_metrics("actual", "score", math.nan).alias("m")).unnest("m")
    assert all(math.isnan(v) for v in result.row(0))


def test_integer_metrics_validate_late_label_after_hash_overflow():
    scores = np.r_[np.zeros(5000, dtype=np.int64), np.arange(1, 1001)]
    labels = (np.arange(6000) % 3 == 0).astype(np.uint32)
    labels[-1] = 2
    with pytest.raises(pl.exceptions.ComputeError, match="binary"):
        pl.DataFrame({"actual": labels, "score": scores}).select(
            pds.query_binary_metrics("actual", "score")
        )


def test_integer_metrics_reject_mismatched_lengths():
    frame = pl.DataFrame({"actual": [0, 1, 0]})
    with pytest.raises(pl.exceptions.ComputeError, match="equal length"):
        frame.select(pds.query_binary_metrics("actual", pl.lit(pl.Series([0, 1], dtype=pl.Int64))))
