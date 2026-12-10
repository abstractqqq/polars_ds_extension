"""Host filtering keeps ordinary regression inputs and outputs aligned."""

import numpy as np
import polars as pl
import polars_ds as pds
import polars_ds.config as config
import pytest


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
@pytest.mark.parametrize("f64", [True, False])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_host_skip_complete_case_fit(monkeypatch, engine, f64, weighted, grouped):
    monkeypatch.setattr(config, "LIN_REG_EXPR_F64", f64)
    rng = np.random.default_rng(272)
    n = 120
    x, z = rng.normal(size=(2, n))
    y = 1 + 2 * (x + 0.3 * z) - 3 * z**2 + rng.normal(scale=0.01, size=n)
    df = pl.DataFrame(
        {
            "x": pl.Series(x).set(pl.Series(np.arange(n) % 11 == 0), None),
            "z": pl.Series(z).set(pl.Series(np.arange(n) % 13 == 5), None),
            "y": pl.Series(y).set(pl.Series(np.arange(n) % 17 == 7), None),
            "w": pl.Series(rng.uniform(0.5, 2, size=n)).set(
                pl.Series(np.arange(n) % 19 == 9), None
            ),
            "g": np.arange(n) // 40,
        }
    )
    df = pl.concat([df.head(9), df.slice(9, 23), df.slice(32)], rechunk=False).slice(2)
    features = [pl.col("x") + 0.3 * pl.col("z"), pl.col("z") ** 2]
    kwargs = dict(
        target="y",
        weights="w" if weighted else None,
        add_bias=True,
        null_policy="SKIP",
        singular_x_tol=0.0,
    )
    coefficients = pds.lin_reg(*features, **kwargs).alias("coefficients")
    predictions = pds.lin_reg(*features, return_pred=True, **kwargs).alias("fit")
    if grouped:
        fits = df.lazy().group_by("g").agg(coefficients).collect(engine=engine).sort("g")
        output = df.lazy().group_by("g").agg(predictions).collect(engine=engine).sort("g")
        rows = output.explode("fit").unnest("fit")
    else:
        fits = df.lazy().select(coefficients).collect(engine=engine)
        rows = df.lazy().select(predictions).collect(engine=engine).unnest("fit")
    assert rows.height == df.height
    scalar_dtype = pl.Float64 if f64 else pl.Float32
    assert rows.schema["pred"] == scalar_dtype
    assert rows.schema["resid"] == scalar_dtype
    dtype = np.float64 if f64 else np.float32
    tolerance = 2e-4 if not f64 else 1e-10
    for i in range(3 if grouped else 1):
        part = df.filter(pl.col("g") == i) if grouped else df
        actual = rows.filter(pl.col("g") == i) if grouped else rows
        data = part.select([features[0].alias("a"), features[1].alias("b"), "y", "w"])
        used = ["a", "b", "y", *(["w"] if weighted else [])]
        keep = np.array([all(v is not None for v in row) for row in data.select(used).iter_rows()])
        design = np.column_stack(
            [
                data["a"].to_numpy().astype(dtype),
                data["b"].to_numpy().astype(dtype),
                np.ones(part.height, dtype=dtype),
            ]
        )
        target = data["y"].to_numpy().astype(dtype)
        lhs, rhs = design[keep].astype(float), target[keep].astype(float)
        if weighted:
            root_weight = np.sqrt(data["w"].to_numpy().astype(dtype)[keep])
            lhs = lhs * root_weight[:, None]
            rhs = rhs * root_weight
        expected = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        np.testing.assert_allclose(
            fits["coefficients"][i], expected, rtol=tolerance, atol=tolerance
        )
        for field in ["pred", "resid"]:
            assert actual[field].is_not_null().to_list() == keep.tolist()
        np.testing.assert_allclose(
            actual["pred"].drop_nulls(), design[keep] @ expected, rtol=tolerance, atol=tolerance
        )
        np.testing.assert_allclose(
            actual["resid"].drop_nulls(), target[keep] - design[keep] @ expected, atol=tolerance
        )


@pytest.mark.parametrize("f64", [True, False])
@pytest.mark.parametrize("gated", [False, True])
def test_host_skip_prediction_struct_validity(monkeypatch, f64, gated):
    monkeypatch.setattr(config, "LIN_REG_EXPR_F64", f64)
    df = pl.DataFrame(
        {"x": [None, 1.0, 2.0, 3.0, 4.0, None], "y": [1.0, 3.0, None, 7.0, 9.0, 11.0]}
    )
    features = [pl.col("x"), pl.col("x") * 2] if gated else [pl.col("x")]
    expr = pds.lin_reg(
        *features, target="y", return_pred=True, add_bias=True, null_policy="skip"
    ).alias("fit")
    out = df.select(expr)
    assert out.height == df.height
    # Retain valid structs with null fields, rather than producing outer-null structs.
    assert out["fit"].is_null().to_list() == [False] * df.height
    result = out.unnest("fit")
    if gated:
        assert result["pred"].null_count() == df.height
        assert result["resid"].null_count() == df.height
    else:
        assert result["pred"].is_null().to_list() == [True, False, True, False, False, True]


@pytest.mark.parametrize("f64", [True, False])
def test_host_skip_preserves_multi_target_restrictions(monkeypatch, f64):
    monkeypatch.setattr(config, "LIN_REG_EXPR_F64", f64)
    df = pl.DataFrame({"x": [None, 1.0, 2.0], "y": [1.0, 3.0, 5.0], "z": [2.0, 6.0, 10.0]})
    with pytest.raises(pl.exceptions.ComputeError, match="not supported for multi-target"):
        df.select(pds.lin_reg("x", target=["y", "z"], null_policy="skip"))


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
@pytest.mark.parametrize("f64", [True, False])
@pytest.mark.parametrize("windowed", [False, True])
def test_host_skip_with_columns_and_over(monkeypatch, engine, f64, windowed):
    monkeypatch.setattr(config, "LIN_REG_EXPR_F64", f64)
    df = pl.DataFrame(
        {"g": [0] * 4 + [1] * 4, "x": [None, 1.0, 2.0, 3.0] * 2, "y": [1.0, 3.0, None, 7.0] * 2}
    )
    expr = pds.lin_reg("x", target="y", return_pred=True, add_bias=True, null_policy="skip")
    if windowed:
        expr = expr.over("g")
    result = df.lazy().with_columns(expr.alias("fit")).collect(engine=engine)
    assert result.height == df.height
    out = result.unnest("fit")
    assert out["pred"].is_null().to_list() == [True, False, True, False] * 2
    np.testing.assert_allclose(out["pred"].drop_nulls(), [3.0, 7.0] * 2, atol=1e-5)
    np.testing.assert_allclose(out["resid"].drop_nulls(), 0, atol=1e-5)
