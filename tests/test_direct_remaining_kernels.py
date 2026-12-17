"""Numerical contracts for the remaining DataFrame-free regression fixes."""

import numpy as np
import polars as pl
import polars_ds as pds
import polars_ds.config as config
import pytest
from scipy.stats import chi2_contingency, f_oneway
from polars_ds.exprs.num import target_encode


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
def test_direct_contingency_and_anova(engine):
    rng = np.random.default_rng(884)
    labels = np.arange(8192) % 17
    other = rng.integers(0, 5, len(labels))
    x = rng.normal(size=len(labels)) + labels / 10
    df = pl.DataFrame({"g": labels, "h": other, "x": x, "z": 2 * x + 3})
    df = pl.concat([df.head(100), df.slice(100)], rechunk=False)
    out = df.lazy().select(pds.chi2("g", "h").alias("c")).collect(engine=engine).unnest("c")
    table = np.zeros((17, 5), dtype=np.int64)
    np.add.at(table, (labels, other), 1)
    expected = chi2_contingency(table, correction=False)
    np.testing.assert_allclose(out.row(0), [expected.statistic, expected.pvalue])
    out = (
        df.lazy()
        .select(pds.f_test("x", "z", group="g").alias("a"))
        .collect(engine=engine)
        .unnest("a")
    )
    expected = f_oneway(*[x[labels == i] for i in range(17)])
    np.testing.assert_allclose(out["statistic"], [expected.statistic] * 2, rtol=1e-10)
    np.testing.assert_allclose(out["pvalue"], [expected.pvalue] * 2, rtol=1e-10)


def test_direct_chi2_null_category_contract():
    df = pl.DataFrame({"g": [None, "a", "a", "b", "b"], "h": ["x", "x", "y", "x", "y"]})
    result = df.select(pds.chi2("g", "h", return_full=True).alias("c")).unnest("c")
    assert result.height == 6
    assert result["statistic"].is_nan().all()
    assert result.filter(pl.col("g").is_null())["E[freq]"].to_list() == [0.0, 0.0]
    assert result["dof"].to_list() == [2] * 6


@pytest.mark.parametrize("dtype", [pl.Float64, pl.UInt32])
def test_direct_target_encoding_preserves_prior_and_filters(dtype):
    df = pl.DataFrame(
        {"g": ["a", "a", "b", None, "b", "empty"], "y": [1.0, 0.0, 1.0, 0.0, None, None]}
    )
    df = df.with_columns(pl.col("y").cast(dtype))
    out = (
        df.select(target_encode("g", "y", min_samples_leaf=2, smoothing=1.0).alias("e"))
        .unnest("e")
        .sort("value")
    )
    alpha = 1 / (1 + np.exp(1))
    assert out["value"].to_list() == ["a", "b"]
    np.testing.assert_allclose(out["to"], [0.5, alpha + (1 - alpha) * 0.5])


def test_direct_float32_fill_matches_least_squares(monkeypatch):
    monkeypatch.setattr(config, "LIN_REG_EXPR_F64", False)
    x = np.arange(32, dtype=np.float32)
    z = np.sin(x).astype(np.float32)
    y = 1 + 2 * x - 3 * z
    xs = pl.Series("x", x).set(pl.Series(np.arange(32) % 7 == 0), None)
    ys = pl.Series("y", y).set(pl.Series(np.arange(32) % 11 == 0), None)
    df = pl.DataFrame({"x": xs, "z": z, "y": ys})
    out = np.asarray(
        df.select(pds.lin_reg("x", "z", target="y", add_bias=True, null_policy="zero")).item()
    )
    valid = df["y"].is_not_null().to_numpy()
    design = np.column_stack([df["x"].fill_null(0).to_numpy(), z, np.ones(32)])[valid]
    expected = np.linalg.lstsq(design, y[valid], rcond=None)[0]
    np.testing.assert_allclose(out, expected, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("nonbinary", [False, True])
def test_target_count_fallback_replays_prefix(nonbinary):
    keys = ["prefix"] * 2600 + [str(i) for i in range(1400)]
    labels = np.arange(4000, dtype=np.uint32) % 2
    if nonbinary:
        # Low cardinality reaches a late non-binary value instead of the cap.
        keys = ["prefix"] * 4000
        labels[-1] = 2
    df = pl.DataFrame({"key": keys, "label": labels})
    out = df.select(
        target_encode("key", "label", min_samples_leaf=2, smoothing=1.0).alias("e")
    ).unnest("e")
    groups = {}
    for key, label in zip(keys, labels):
        total, count = groups.get(key, (0, 0))
        groups[key] = (total + int(label), count + 1)
    prior = labels.mean()
    expected = {}
    for key, (total, count) in groups.items():
        alpha = 1 / (1 + np.exp(-(count - 2)))
        expected[key] = alpha * total / count + (1 - alpha) * prior
    for key, value in out.iter_rows():
        assert value == pytest.approx(expected[key])
    assert out.height == len(expected)
