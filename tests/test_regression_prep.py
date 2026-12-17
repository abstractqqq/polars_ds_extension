"""Contracts for shared DataFrame-free regression matrix preparation."""

import numpy as np
import polars as pl
import polars_ds as pds
import polars_ds.config as config
import pytest


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
@pytest.mark.parametrize("f64", [True, False])
@pytest.mark.parametrize("layout", ["plain", "offset", "chunks"])
def test_skip_coefficients_and_row_alignment(monkeypatch, engine, f64, layout):
    monkeypatch.setattr(config, "LIN_REG_EXPR_F64", f64)
    rng = np.random.default_rng(812)
    n = 80
    x, z = rng.normal(size=(2, n))
    y = 2 * x - 3 * z + 1 + rng.normal(scale=0.01, size=n)
    df = pl.DataFrame(
        {
            "x": pl.Series(x).set(pl.Series(np.arange(n) % 11 == 0), None),
            "z": pl.Series(z).set(pl.Series(np.arange(n) % 13 == 0), None),
            "y": pl.Series(y).set(pl.Series(np.arange(n) % 17 == 0), None),
        }
    )
    if layout == "offset":
        df = df.slice(3, 69)
    elif layout == "chunks":
        df = pl.concat([df.head(9), df.slice(9, 24), df.slice(33)], rechunk=False)
    valid = np.array([all(v is not None for v in row) for row in df.iter_rows()])
    dtype = np.float64 if f64 else np.float32
    design = np.column_stack([df["x"].to_numpy(), df["z"].to_numpy(), np.ones(df.height)]).astype(
        dtype
    )
    target = df["y"].to_numpy().astype(dtype)
    expected = np.linalg.lstsq(
        design[valid].astype(float), target[valid].astype(float), rcond=None
    )[0]
    kwargs = dict(target="y", add_bias=True, null_policy="skip", singular_x_tol=0.0)
    coefficients = df.lazy().select(pds.lin_reg("x", "z", **kwargs)).collect(engine=engine).item()
    tolerance = 2e-5 if not f64 else 1e-10
    np.testing.assert_allclose(coefficients, expected, rtol=tolerance, atol=tolerance)
    out = (
        df.lazy()
        .select(pds.lin_reg("x", "z", return_pred=True, **kwargs).alias("fit"))
        .collect(engine=engine)
        .unnest("fit")
    )
    assert out.height == df.height
    for field in ["pred", "resid"]:
        assert out[field].is_not_null().to_list() == valid.tolist()
    np.testing.assert_allclose(
        out["pred"].drop_nulls(), design[valid] @ expected, rtol=tolerance, atol=tolerance
    )
    np.testing.assert_allclose(
        out["resid"].drop_nulls(), target[valid] - design[valid] @ expected, atol=tolerance
    )


@pytest.mark.parametrize("f64", [True, False])
@pytest.mark.parametrize("missing", ["x", "y"])
def test_ignore_preserves_null_to_nan(monkeypatch, f64, missing):
    monkeypatch.setattr(config, "LIN_REG_EXPR_F64", f64)
    df = pl.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [1.0, 3.0, 5.0, 7.0]})
    df = df.with_columns(
        pl.when(pl.int_range(pl.len()) == 1).then(None).otherwise(pl.col(missing)).alias(missing)
    )
    coefficients = df.select(
        pds.lin_reg("x", target="y", add_bias=True, null_policy="ignore", singular_x_tol=0.0)
    ).item()
    assert np.isnan(np.asarray(coefficients)).all()
    with pytest.raises(pl.exceptions.ComputeError, match="null values found"):
        df.select(pds.lin_reg("x", target="y", null_policy="raise"))


@pytest.mark.parametrize("f64", [True, False])
def test_skip_keeps_nan_with_aligned_weights(monkeypatch, f64):
    monkeypatch.setattr(config, "LIN_REG_EXPR_F64", f64)
    df = pl.DataFrame({"x": [0.0, 1.0, np.nan, 3.0], "y": [1.0, 3.0, 5.0, 7.0], "w": [1.0] * 4})
    assert np.isnan(
        np.asarray(
            df.select(pds.lin_reg("x", target="y", null_policy="skip", singular_x_tol=0.0)).item()
        )
    ).all()
    df = df.with_columns(
        pl.when(pl.int_range(pl.len()) == 1).then(None).otherwise(pl.col("x")).alias("x")
    )
    coefficients = df.select(
        pds.lin_reg("x", target="y", weights="w", null_policy="skip", singular_x_tol=0.0)
    ).item()
    assert np.isnan(np.asarray(coefficients)).all()


@pytest.mark.parametrize("f64", [True, False])
def test_skip_handles_same_named_expressions_and_groups(monkeypatch, f64):
    monkeypatch.setattr(config, "LIN_REG_EXPR_F64", f64)
    x = np.linspace(-1, 1, 20)
    df = pl.DataFrame(
        {
            "x": pl.Series(np.tile(x, 2)).set(pl.Series(np.tile(np.arange(20) % 7 == 0, 2)), None),
            "y": np.tile(1 + 2 * x + 0.5 * x**2, 2),
            "g": [0] * 20 + [1] * 20,
        }
    )
    expression = pds.lin_reg(
        pl.col("x"), pl.col("x") ** 2, target="y", add_bias=True, null_policy="skip"
    )
    out = df.lazy().group_by("g").agg(expression.alias("fit")).collect()
    for coefficients in out["fit"]:
        np.testing.assert_allclose(coefficients, [2, 0.5, 1], atol=2e-4 if not f64 else 1e-10)


@pytest.mark.parametrize("f64", [True, False])
@pytest.mark.parametrize("empty", [False, True])
def test_skip_insufficient_rows(monkeypatch, f64, empty):
    monkeypatch.setattr(config, "LIN_REG_EXPR_F64", f64)
    df = pl.DataFrame({"x": pl.Series([None, None, 1.0], dtype=pl.Float64), "y": [1.0, 2.0, 3.0]})
    if empty:
        df = df.head(0)
    with pytest.raises(pl.exceptions.ComputeError, match="empty|number of samples"):
        df.select(pds.lin_reg("x", target="y", add_bias=True, null_policy="skip"))
