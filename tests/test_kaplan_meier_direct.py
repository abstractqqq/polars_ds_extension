"""Contracts for direct Series Kaplan–Meier aggregation."""

import numpy as np
import polars as pl
import polars_ds as pds
import pytest


@pytest.mark.parametrize("dtype", [pl.Int64, pl.UInt64, pl.Float32, pl.Float64])
@pytest.mark.parametrize("engine", ["auto", "streaming", "in-memory"])
def test_km_direct_matches_reference(dtype, engine):
    kaplan_meier_estimator = pytest.importorskip(
        "sksurv.nonparametric", reason="scikit-survival does not support Python 3.15"
    ).kaplan_meier_estimator
    rng = np.random.default_rng(72)
    times = rng.integers(1, 400, 8192)
    status = rng.random(8192) < 0.7
    expected_t, expected_p = kaplan_meier_estimator(status, times)
    df = pl.DataFrame({"s": status, "t": times}).with_columns(pl.col("t").cast(dtype))
    result = (
        df.lazy()
        .select(pds.query_kaplan_meier_prob("s", "t").alias("km"))
        .collect(engine=engine)
        .unnest("km")
    )
    assert result.schema == {"t": dtype, "prob": pl.Float64}
    np.testing.assert_array_equal(result["t"], expected_t)
    np.testing.assert_allclose(result["prob"], expected_p, atol=1e-14)


def test_km_nulls_and_grouped_chunks():
    df = pl.DataFrame({"s": [1, None, 1, 0, 1, 0], "t": [None, 1, 1, 2, 2, 3]})
    chunked = pl.concat([df.head(2), df.tail(4)], rechunk=False)
    result = chunked.select(pds.query_kaplan_meier_prob("s", "t").alias("km")).unnest("km")
    assert result["t"].to_list() == [None, 1, 2, 3]
    np.testing.assert_allclose(result["prob"], [5 / 6, 2 / 3, 4 / 9, 4 / 9])
    grouped = pl.concat([df.with_columns(pl.lit(g).alias("g")) for g in [0, 1]], rechunk=False)
    out = (
        grouped.lazy()
        .group_by("g")
        .agg(pds.query_kaplan_meier_prob("s", "t").alias("km"))
        .collect()
    )
    for values in out["km"]:
        np.testing.assert_allclose([v["prob"] for v in values], result["prob"])


def test_km_exact_large_integer_keys_and_sorted_slices():
    df = pl.DataFrame(
        {"s": [1, 0, 1, 0], "t": pl.Series([2**63 + i for i in range(4)], dtype=pl.UInt64)}
    )
    result = df.select(pds.query_kaplan_meier_prob("s", "t").alias("km")).unnest("km")
    assert result["t"].to_list() == df["t"].to_list()
    np.testing.assert_allclose(result["prob"], [0.75, 0.75, 0.375, 0.375])
    sorted_df = pl.DataFrame({"s": [0, 1, 1, 0], "t": [1, 1, 2, 2]}).set_sorted("t")
    result = sorted_df.select(pds.query_kaplan_meier_prob("s", "t").alias("km")).unnest("km")
    np.testing.assert_allclose(result["prob"], [0.75, 0.375])


def test_km_nan_infinity_and_signed_zero_keys():
    df = pl.DataFrame({"s": [0, 1, 0, 1, 0, 1], "t": [-np.inf, -0.0, 0.0, np.inf, np.nan, np.nan]})
    result = df.select(pds.query_kaplan_meier_prob("s", "t").alias("km")).unnest("km")
    assert result.height == 4
    assert result["t"].to_list()[:3] == [-np.inf, 0.0, np.inf]
    assert np.isnan(result["t"][-1])
    np.testing.assert_allclose(result["prob"], [1.0, 0.8, 8 / 15, 4 / 15])


def test_km_empty_and_all_null_status():
    empty = pl.DataFrame(
        {"s": pl.Series([], dtype=pl.UInt32), "t": pl.Series([], dtype=pl.Float64)}
    )
    result = empty.select(pds.query_kaplan_meier_prob("s", "t").alias("km")).unnest("km")
    assert result.schema == {"t": pl.Float64, "prob": pl.Float64}
    assert result.height == 0
    nulls = pl.DataFrame(
        {
            "s": pl.Series([None, None], dtype=pl.UInt32),
            "t": pl.Series([None, None], dtype=pl.Float64),
        }
    )
    result = nulls.select(pds.query_kaplan_meier_prob("s", "t").alias("km")).unnest("km")
    assert result.to_dict(as_series=False) == {"t": [None], "prob": [1.0]}
