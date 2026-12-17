"""Contracts for plugins that previously executed Rust LazyFrames internally."""

import math

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal
import polars_ds as pds
from polars_ds.exprs.num import target_encode
import pytest
from scipy.stats import chi2_contingency, f_oneway


def evaluate(df, expression, engine):
    if engine == "eager":
        return df.select(expression)
    return df.lazy().select(expression).collect(engine=engine)


@pytest.mark.parametrize("engine", ["eager", "auto", "streaming", "in-memory"])
def test_conditional_entropy_null_categories_and_chunks(engine):
    df = pl.concat(
        [
            pl.DataFrame({"x": ["a", "a", None], "y": ["u", "v", "u"]}),
            pl.DataFrame({"x": ["b", "b", "a"], "y": ["u", None, None]}),
        ],
        rechunk=False,
    )
    # y=u has probabilities 1/3 for each x; the null-y group is split equally.
    expected = 0.5 * math.log(3) + (2 / 6) * math.log(2)
    result = evaluate(df, pds.query_cond_entropy("x", "y"), engine).item()
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("engine", ["eager", "auto", "streaming", "in-memory"])
def test_encoders_drop_null_pairs_and_preserve_smoothing(engine):
    df = pl.DataFrame(
        {
            "category": ["a", "b", "a", "b", "c", None, "a"],
            "target": [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, None],
        }
    )
    woe = (
        evaluate(df, pds.woe_discrete("category", "target").alias("out"), engine)
        .unnest("out")
        .sort("value")
    )
    good = np.array([2 / 4, 1 / 4, 2 / 4])
    bad = np.array([2 / 5, 3 / 5, 1 / 5])
    np.testing.assert_allclose(woe["woe"], np.log(good / bad))
    iv = (
        evaluate(
            df, pds.info_value_discrete("category", "target", return_sum=False).alias("out"), engine
        )
        .unnest("out")
        .sort("value")
    )
    np.testing.assert_allclose(iv["iv"], (good - bad) * np.log(good / bad))
    encoded = (
        evaluate(
            df,
            target_encode("category", "target", min_samples_leaf=2, smoothing=1).alias("out"),
            engine,
        )
        .unnest("out")
        .sort("value")
    )
    alpha = 1 / (1 + np.exp(-(np.array([2, 2, 1]) - 2)))
    # Global target mean includes the null-category observation, as before.
    expected = alpha * np.array([0.5, 0.0, 1.0]) + (1 - alpha) * (3 / 6)
    np.testing.assert_allclose(encoded["to"], expected)


@pytest.mark.parametrize("engine", ["eager", "auto", "streaming", "in-memory"])
def test_chi2_full_includes_unobserved_pairs(engine):
    df = pl.DataFrame({"a": ["x", "x", "y", "y", "y"], "b": [0, 0, 0, 1, 1]})
    result = (
        evaluate(df, pds.chi2("a", "b", return_full=True).alias("out"), engine)
        .unnest("out")
        .sort(["a", "b"])
    )
    statistic, pvalue, dof, expected = chi2_contingency([[2, 0], [1, 2]], correction=False)
    assert result.height == 4
    np.testing.assert_allclose(result["E[freq]"], expected.ravel())
    np.testing.assert_allclose(result["statistic"], statistic)
    np.testing.assert_allclose(result["pvalue"], pvalue)
    assert result["dof"].to_list() == [dof] * 4


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
@pytest.mark.parametrize("engine", ["eager", "auto", "streaming", "in-memory"])
def test_f_test_multiple_features(dtype, engine):
    df = pl.DataFrame(
        {
            "g": ["a", "b", "a", "b", "a", "b"],
            "x": [1.0, 4.0, 2.0, 5.0, 3.0, 7.0],
            "y": [4.0, 1.0, 2.0, 3.0, 5.0, 4.0],
        }
    ).with_columns(pl.col("x", "y").cast(dtype))
    out = evaluate(df, pds.f_test("x", "y", group="g").alias("out"), engine).unnest("out")
    expected = [
        f_oneway(df.filter(pl.col("g") == "a")[name], df.filter(pl.col("g") == "b")[name])
        for name in ["x", "y"]
    ]
    np.testing.assert_allclose(out["statistic"], [e.statistic for e in expected], rtol=1e-6)
    np.testing.assert_allclose(out["pvalue"], [e.pvalue for e in expected], rtol=1e-6)


@pytest.mark.parametrize("engine", ["auto", "streaming", "in-memory"])
def test_outer_grouped_query_retains_plugin_contracts(engine):
    df = pl.DataFrame(
        {
            "g": ["a", "a", "b", "b", "a", "b"],
            "x": [0.0, None, 1.0, 2.0, 2.0, 3.0],
            "y": [1.0, 3.0, 3.0, 5.0, 5.0, 7.0],
            "label": [0, 1, 0, 1, 1, 0],
            "score": [0.2, 0.8, 0.2, 0.8, 0.8, 0.2],
        }
    )
    expressions = [
        pds.lin_reg("x", target="y", add_bias=True, null_policy="zero").alias("lr"),
        pds.query_roc_auc("label", "score").alias("auc"),
        pds.query_cond_entropy("label", "score").alias("entropy"),
    ]
    actual = df.lazy().group_by("g").agg(expressions).collect(engine=engine).sort("g")
    expected = pl.concat(
        [
            df.filter(pl.col("g") == group).select(pl.lit(group).alias("g"), *expressions)
            for group in ["a", "b"]
        ]
    )
    assert_frame_equal(actual, expected)


@pytest.mark.parametrize("engine", ["eager", "auto", "streaming", "in-memory"])
def test_discrete_psi_preserves_full_join_null_keys(engine):
    df = pl.DataFrame({"new": ["a", "b", None], "baseline": ["a", "c", None]})
    result = evaluate(
        df, pds.psi_discrete("new", "baseline", return_report=True).alias("out"), engine
    ).unnest("out")
    # The historical full join does not match null keys. Preserve the two null
    # rows, including their separate percentages, rather than merging them.
    assert result.height == 5
    percentages = sorted(zip(result["baseline_pct"], result["actual_pct"]))
    expected = sorted(
        [(1 / 3, 1 / 3), (0.0001, 1 / 3), (1 / 3, 0.0001), (0.0001, 1 / 3), (1 / 3, 0.0001)]
    )
    np.testing.assert_allclose(percentages, expected)
    b, a = result["baseline_pct"].to_numpy(), result["actual_pct"].to_numpy()
    np.testing.assert_allclose(result["psi_bin"], (b - a) * np.log(b / a))


@pytest.mark.parametrize("engine", ["eager", "auto", "streaming", "in-memory"])
@pytest.mark.parametrize("label", [0, 1])
def test_confusion_matrix_missing_class_keeps_nan_fields(label, engine):
    df = pl.DataFrame({"actual": [label] * 3, "pred": [0.0, 0.5, 1.0]})
    result = evaluate(
        df, pds.query_confusion_matrix("actual", "pred", all_metrics=True).alias("out"), engine
    ).unnest("out")
    assert math.isnan(result["tpr" if label == 0 else "fpr"][0])
    assert math.isnan(result["mcc"][0])
    assert not result.null_count().to_numpy().any()
