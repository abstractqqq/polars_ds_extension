"""Host-side predictor fill retains regression precision and row semantics."""

import numpy as np
import polars as pl
import polars_ds as pds
import polars_ds.config as config
import pytest
from polars_ds.exprs.expr_linear import _lin_reg_predictors


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
@pytest.mark.parametrize("f64", [True, False])
@pytest.mark.parametrize(
    "policy,value", [("zero", 0.0), ("ONE", 1.0), ("0.1", 0.1), ("-1.25e-3", -0.00125)]
)
@pytest.mark.parametrize("weighted", [False, True])
def test_host_fill_coefficients_and_prediction_alignment(
    monkeypatch, engine, f64, policy, value, weighted
):
    monkeypatch.setattr(config, "LIN_REG_EXPR_F64", f64)
    dtype = pl.Float64 if f64 else pl.Float32
    np_type = np.float64 if f64 else np.float32
    x = np.linspace(-2, 3, 32)
    z = np.sin(np.arange(32))
    y = 1 + 2 * x - 3 * z
    null_x = np.arange(32) % 7 == 0
    null_y = np.zeros(32, dtype=bool) if weighted else np.arange(32) % 11 == 0
    df = pl.DataFrame(
        {
            "x": pl.Series(x).set(pl.Series(null_x), None),
            "z": z,
            "y": pl.Series(y).set(pl.Series(null_y), None),
            "w": np.linspace(1, 2, 32),
        }
    )
    # Fill the expression result, not its constituent columns.
    feature = (x + z).astype(np_type)
    feature[null_x] = np_type(value)
    design = np.column_stack([feature, (2 * z).astype(np_type), np.ones(32)]).astype(np_type)
    valid = ~null_y
    rhs = y.astype(np_type)[valid]
    fit_design = design[valid].astype(float)
    if weighted:
        weights = np.sqrt(df["w"].to_numpy().astype(np_type)[valid])
        fit_design = fit_design * weights[:, None]
        rhs = rhs * weights
    expected = np.linalg.lstsq(fit_design, rhs, rcond=None)[0]
    kwargs = dict(target="y", add_bias=True, null_policy=policy, weights="w" if weighted else None)
    coefficients = (
        df.lazy()
        .select(pds.lin_reg("x + z", pl.col("z") * 2, **kwargs))
        .collect(engine=engine)
        .item()
    )
    tolerance = 3e-4 if not f64 else 1e-10
    np.testing.assert_allclose(np.asarray(coefficients), expected, rtol=tolerance, atol=tolerance)
    result = (
        df.lazy()
        .select(pds.lin_reg("x + z", pl.col("z") * 2, return_pred=True, **kwargs).alias("r"))
        .collect(engine=engine)
        .unnest("r")
    )
    assert result.height == df.height
    assert result["pred"].is_null().to_list() == null_y.tolist()
    assert result["resid"].is_null().to_list() == null_y.tolist()
    np.testing.assert_allclose(
        result["pred"].drop_nulls(), design[valid] @ expected, rtol=tolerance, atol=tolerance
    )
    assert result.schema == {"pred": dtype, "resid": dtype}


@pytest.mark.parametrize("f64", [True, False])
def test_host_fill_multi_target_null_rejection_and_groups(monkeypatch, f64):
    monkeypatch.setattr(config, "LIN_REG_EXPR_F64", f64)
    df = pl.DataFrame(
        {
            "x": [None, 1.0, 2.0, 3.0, None, 1.0, 2.0, 3.0],
            "y": [1.0, 3.0, 5.0, 7.0] * 2,
            "z": [2.0, 6.0, 10.0, 14.0] * 2,
            "g": [0] * 4 + [1] * 4,
        }
    )
    out = (
        df.lazy()
        .group_by("g")
        .agg(pds.lin_reg("x", target="y", add_bias=True, null_policy="zero").alias("fit"))
        .collect()
    )
    for coefficients in out["fit"]:
        np.testing.assert_allclose(coefficients, [2.0, 1.0], atol=1e-5)
    good = df.select(pds.lin_reg("x", target=["y", "z"], add_bias=True, null_policy="zero")).item()
    assert good is not None
    invalid = df.with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col("y")).alias("y")
    )
    with pytest.raises(pl.exceptions.ComputeError, match="targets contain nulls"):
        invalid.select(pds.lin_reg("x", target=["y", "z"], null_policy="zero"))


def test_float32_fill_literal_avoids_double_rounding():
    # This decimal is just above the midpoint between adjacent Float32 values.
    expression = _lin_reg_predictors(["x"], pl.Float32, "1.0000000596046448")[0]
    result = pl.DataFrame({"x": pl.Series([None], dtype=pl.Float64)}).select(expression).item()
    assert result == float(np.nextafter(np.float32(1), np.float32(2)))


@pytest.mark.parametrize("f64", [True, False])
def test_weighted_null_target_rejection_is_preserved(monkeypatch, f64):
    monkeypatch.setattr(config, "LIN_REG_EXPR_F64", f64)
    df = pl.DataFrame({"x": [None, 1.0, 2.0, 3.0], "y": [None, 2.0, 4.0, 6.0], "w": [1.0] * 4})
    with pytest.raises(pl.exceptions.ComputeError, match="weights length does not match"):
        df.select(pds.lin_reg("x", target="y", weights="w", null_policy="zero"))


@pytest.mark.parametrize("f64", [True, False])
@pytest.mark.parametrize("multi", [True, False])
def test_host_filled_short_input_cannot_enter_unchecked_copy(monkeypatch, f64, multi):
    monkeypatch.setattr(config, "LIN_REG_EXPR_F64", f64)
    df = pl.DataFrame({"y": [1.0, 2.0, 3.0], "z": [2.0, 4.0, 6.0]})
    # Filling removes the null flag, but must not bypass shape validation.
    short = pl.lit(pl.Series("short", [None, 1.0], dtype=pl.Float64))
    with pytest.raises((pl.exceptions.ComputeError, pl.exceptions.ShapeError)):
        df.select(pds.lin_reg(short, target=["y", "z"] if multi else "y", null_policy="zero"))
