"""Conditional entropy matches independent joint/marginal category counts."""

from collections import Counter
import math

import numpy as np
import polars as pl
import polars_ds as pds
import pytest


def canonical(value):
    if value is None:
        return ("null",)
    if isinstance(value, float) and math.isnan(value):
        return ("nan",)
    if isinstance(value, list):
        return tuple(canonical(v) for v in value)
    return value


def reference(x, y):
    pairs = list(zip(map(canonical, x), map(canonical, y)))
    counts = Counter(pairs)
    marginal = Counter(b for _, b in pairs)
    return -sum(
        count / len(pairs) * math.log(count / marginal[b]) for (_, b), count in counts.items()
    )


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
@pytest.mark.parametrize(
    "dtype",
    [
        pl.String,
        pl.Int64,
        pl.UInt64,
        pl.Float64,
        pl.Boolean,
        pl.Categorical,
        pl.Enum(["a", "b", "c"]),
        pl.List(pl.Int64),
    ],
)
def test_entropy_category_semantics(engine, dtype):
    left = [0, 0, 1, 2, None, 1, 2, None, 0]
    right = [0, 1, 0, 1, 0, None, 2, None, 1]

    def convert(value):
        if value is None:
            return None
        if dtype in [pl.String, pl.Categorical, pl.Enum(["a", "b", "c"])]:
            return "abc"[value]
        if dtype == pl.UInt64:
            return 2**63 + value
        if dtype == pl.Boolean:
            return bool(value % 2)
        if dtype == pl.List(pl.Int64):
            return [value, None]
        return value

    x = pl.Series("x", list(map(convert, left)), dtype=dtype)
    y = pl.Series("y", list(map(convert, right)), dtype=dtype)
    df = pl.DataFrame([x, y])
    df = pl.concat([df.head(3), df.slice(3)], rechunk=False).slice(1)
    expected = reference(df["x"].to_list(), df["y"].to_list())
    out = df.lazy().select(pds.query_cond_entropy("x", "y")).collect(engine=engine).item()
    assert out == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
def test_entropy_nan_zero_empty_and_grouped(engine):
    df = pl.DataFrame(
        {
            "x": [np.nan, -0.0, 0.0, np.nan, None, 1.0] * 2,
            "y": [0.0, -0.0, 0.0, 1.0, None, np.nan] * 2,
            "g": [0] * 6 + [1] * 6,
        }
    )
    expected = reference(df["x"].to_list(), df["y"].to_list())
    out = (
        df.lazy()
        .group_by("g")
        .agg(pds.query_cond_entropy("x", "y").alias("h"))
        .collect(engine=engine)
    )
    np.testing.assert_allclose(out["h"], expected)
    assert df.head(0).select(pds.query_cond_entropy("x", "y")).item() == 0.0
    assert df.select(pds.query_cond_entropy("x", "x")).item() == 0.0


def test_entropy_large_random_counts():
    rng = np.random.default_rng(319)
    df = pl.DataFrame({"x": rng.integers(0, 37, 8192), "y": rng.integers(0, 11, 8192)})
    expected = reference(df["x"].to_list(), df["y"].to_list())
    assert df.select(pds.query_cond_entropy("x", "y")).item() == pytest.approx(expected)


def test_string_entropy_cardinality_fallback_replays_prefix():
    x = ["prefix"] * 5000 + [str(i) for i in range(5000)]
    y = [None] * 7000 + ["other"] * 3000
    df = pl.DataFrame({"x": x, "y": pl.Series(y, dtype=pl.String)})
    assert df.select(pds.query_cond_entropy("x", "y")).item() == pytest.approx(reference(x, y))
