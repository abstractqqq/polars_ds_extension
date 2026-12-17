"""Independent contracts for category, PSI and rank kernels without DataFrames."""

import numpy as np
import polars as pl
import polars_ds as pds
import pytest
from scipy.stats import kendalltau

from polars_ds.exprs.num import target_encode


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
@pytest.mark.parametrize("dtype", [pl.Boolean, pl.UInt32, pl.Int64, pl.Float32, pl.Float64])
@pytest.mark.parametrize("n", [64, 8192])
def test_binary_encoders(engine, dtype, n):
    keys = [None if i % 29 == 0 else str(i % 17) for i in range(n)]
    labels = [None if i % 31 == 0 else i % 2 for i in range(n)]
    df = pl.DataFrame({"key": keys, "y": pl.Series(labels).cast(dtype)})
    # Slice offsets, independent null patterns and multiple Arrow chunks.
    df = pl.concat([df.head(27), df.slice(27)], rechunk=False).slice(3)
    groups = {}
    for key, label in df.iter_rows():
        if key is not None and label is not None:
            total, count = groups.get(key, (0, 0))
            groups[key] = (total + int(label), count + 1)
    total_good = sum(g for g, _ in groups.values())
    total_bad = sum(c - g for g, c in groups.values())
    prior = df["y"].mean()
    for expr, field in [
        (target_encode("key", "y", min_samples_leaf=20, smoothing=10.0), "to"),
        (pds.woe_discrete("key", "y"), "woe"),
        (pds.info_value_discrete("key", "y", return_sum=False), "iv"),
    ]:
        result = df.lazy().select(expr.alias("out")).collect(engine=engine).unnest("out")
        assert result.height == len(groups)
        for key, value in result.iter_rows():
            good, count = groups[key]
            g = (good + 1) / (total_good + 2)
            b = (count - good + 1) / (total_bad + 2)
            alpha = 1 / (1 + np.exp(-(count - 20) / 10))
            expected = {
                "to": alpha * good / count + (1 - alpha) * prior,
                "woe": np.log(g / b),
                "iv": (g - b) * np.log(g / b),
            }[field]
            assert value == pytest.approx(expected)


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float32, pl.Float64])
def test_nonbinary_woe_fallback(dtype):
    df = pl.DataFrame({"key": ["a", "b", "a", None, "empty"], "y": [0, 2, 1, 1, None]})
    df = df.with_columns(pl.col("y").cast(dtype))
    out = df.select(pds.woe_discrete("key", "y").alias("out")).unnest("out").sort("value")
    assert out["value"].to_list() == ["a", "b"]
    np.testing.assert_allclose(out["woe"], [np.log(0.4), np.inf])


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
@pytest.mark.parametrize(
    "values", [[-np.inf, -0.0, 0.0, 1.0, np.nan, None], [1, 1, 2, 3, None, None]]
)
def test_discrete_psi_numeric_equality(engine, values):
    baseline = list(reversed(values))
    df = pl.DataFrame({"actual": values, "base": baseline})
    out = (
        df.lazy()
        .select(pds.psi_discrete("actual", "base", return_report=True).alias("out"))
        .collect(engine=engine)
        .unnest("out")
    )
    # Equal distributions: non-null keys match, but each side's null key remains
    # separate. Signed zero and all NaNs each denote one category.
    null_rows = out.filter(
        pl.col("actual_category").is_null() & pl.col("baseline_category").is_null()
    )
    assert null_rows.height == 2
    matched = out.filter(pl.col("actual_category").is_not_null())
    np.testing.assert_allclose(matched["psi_bin"], 0)
    fraction = values.count(None) / len(values)
    np.testing.assert_allclose(sorted(null_rows["baseline_pct"]), [0.0001, fraction])
    np.testing.assert_allclose(sorted(null_rows["actual_pct"]), [0.0001, fraction])


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
def test_numeric_psi_boundaries_and_empty(engine):
    df = pl.DataFrame(
        {"a": [-2.0, -0.0, 0.0, 1.0, 3.0, None], "b": [-1.0, 0.0, 0.5, 1.0, 2.0, None]}
    )
    df = pl.concat([df.head(2), df.slice(2)], rechunk=False)
    out = (
        df.lazy()
        .select(pds.psi_w_breakpoints("a", "b", [-1.0, 0.0, 1.0]).alias("p"))
        .collect(engine=engine)
        .unnest("p")
    )
    b = np.array([1, 1, 2, 1]) / 5
    a = np.array([1, 2, 1, 1]) / 5
    np.testing.assert_allclose(out["baseline_pct"], b)
    np.testing.assert_allclose(out["actual_pct"], a)
    np.testing.assert_allclose(out["psi_bin"], (b - a) * np.log(b / a))
    empty = df.head(0).select(pds.psi_w_breakpoints("a", "b", [0.0]).alias("p")).unnest("p")
    assert empty["psi_bin"].is_nan().all()


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
@pytest.mark.parametrize("n", [0, 1, 64, 8192])
@pytest.mark.parametrize("with_nulls", [False, True])
def test_rank_correlations(engine, n, with_nulls):
    rng = np.random.default_rng(547)
    x = pl.Series("x", rng.integers(0, 7, n), dtype=pl.Float64)
    y = pl.Series("y", rng.integers(0, 5, n), dtype=pl.Float64)
    if with_nulls and n > 3:
        x = x.set(pl.Series(np.arange(n) % 11 == 0), None)
        y = y.set(pl.Series(np.arange(n) % 13 == 0), None)
    df = pl.DataFrame([x, y])
    df = pl.concat([df.head(7), df.slice(7)], rechunk=False)
    result = (
        df.lazy()
        .select(pds.kendall_tau("x", "y").alias("k"), pds.xi_corr("x", "y", seed=71).alias("xi"))
        .collect(engine=engine)
    )
    complete = df.drop_nulls()
    expected = kendalltau(complete["x"].to_numpy(), complete["y"].to_numpy()).statistic
    np.testing.assert_allclose(result["k"], expected, equal_nan=True)
    ranks = df.select(
        pl.col("x").rank("random", seed=71).alias("x"),
        pl.col("y").rank("max").cast(pl.Float64).alias("r"),
        (-pl.col("y")).rank("max").cast(pl.Float64).alias("l"),
    ).sort("x")
    r, reverse_ranks = ranks["r"].to_numpy(), ranks["l"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        expected_xi = 1 - (n / 2) * np.nansum(np.abs(np.diff(r))) / np.nansum(
            reverse_ranks * (n - reverse_ranks)
        )
    np.testing.assert_allclose(result["xi"], expected_xi, equal_nan=True)


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
def test_grouped_direct_kernels(engine):
    df = pl.DataFrame(
        {
            "group": [0, 0, 0, 1, 1, 1],
            "a": [1, 2, 3, 3, 2, 1],
            "b": [1, 2, 3, 1, 2, 3],
            "y": [0, 1, 1, 0, 0, 1],
        }
    )
    exprs = [
        pds.kendall_tau("a", "b").alias("k"),
        pds.xi_corr("a", "b", seed=4).alias("xi"),
        pds.woe_discrete("a", "y").alias("w"),
        target_encode("a", "y").alias("t"),
        pds.psi_discrete("a", "b").alias("psi"),
    ]
    out = df.lazy().group_by("group").agg(exprs).collect(engine=engine).sort("group")
    np.testing.assert_allclose(out["k"], [1, -1])
    np.testing.assert_allclose(out["psi"], 0)
    assert out["w"].list.len().to_list() == [3, 3]
    assert out["t"].list.len().to_list() == [3, 3]


def test_psi_large_integer_keys_remain_distinct():
    first = 2**63 + 17
    df = pl.DataFrame(
        {
            "a": pl.Series([first, first + 1, first], dtype=pl.UInt64),
            "b": pl.Series([first, first + 1, first + 1], dtype=pl.UInt64),
        }
    )
    out = (
        df.select(pds.psi_discrete("a", "b", return_report=True).alias("p"))
        .unnest("p")
        .sort("actual_category")
    )
    assert out["actual_category"].to_list() == [first, first + 1]
    np.testing.assert_allclose(out["actual_pct"], [2 / 3, 1 / 3])
    np.testing.assert_allclose(out["baseline_pct"], [1 / 3, 2 / 3])


def test_psi_uneven_string_counts_stay_aligned():
    df = pl.DataFrame({"a": ["a", "a", "a", "b", "c", None], "b": ["c", "b", "a", "a", None, "a"]})
    for _ in range(12):
        out = df.select(pds.psi_discrete("a", "b", return_report=True).alias("p")).unnest("p")
        matched = out.filter(pl.col("actual_category").is_not_null()).sort("actual_category")
        np.testing.assert_allclose(matched["actual_pct"], [3 / 6, 1 / 6, 1 / 6])
        np.testing.assert_allclose(matched["baseline_pct"], matched["actual_pct"])
        np.testing.assert_allclose(matched["psi_bin"], 0)
