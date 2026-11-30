"""Production plugin coverage for the Faer-only optimizer build."""

import numpy as np
import polars as pl
import polars_ds as pds
import pytest
from scipy.special import expit


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("l1,l2", [(0.0, 0.0), (0.0, 0.1), (0.03, 0.0), (0.03, 0.1)])
def test_logistic_faer_penalties_and_predictions(bias, l1, l2):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(256, 3))
    y = (rng.random(256) < expit(x @ np.array([0.8, -0.5, 0.2]) + 0.3)).astype(float)
    frame = pl.from_numpy(x, schema=["x0", "x1", "x2"]).with_columns(y=pl.Series(y))
    options = dict(target="y", add_bias=bias, l1_reg=l1, l2_reg=l2, tol=1e-8, max_iter=500)
    weights = frame.select(pds.logistic_reg("x0", "x1", "x2", **options)).item().to_numpy()
    design = np.column_stack([x, np.ones(len(x))]) if bias else x
    probabilities = expit(design @ weights)
    actual = (
        frame.select(pds.logistic_reg("x0", "x1", "x2", return_pred=True, **options))
        .to_series()
        .to_numpy()
    )
    assert np.all(np.isfinite(weights))
    np.testing.assert_allclose(actual, probabilities, atol=1e-10, rtol=1e-10)

    # Check the convex objective's optimality conditions independently of the solver.
    gradient = design.T @ (probabilities - y) / len(y)
    regularized = len(weights) - int(bias)
    gradient[:regularized] += l2 * weights[:regularized]
    # The existing convention includes the intercept in L1, and excludes it from L2.
    residual = np.where(
        np.abs(weights) > 1e-7,
        gradient + l1 * np.sign(weights),
        np.maximum(np.abs(gradient) - l1, 0.0),
    )
    assert np.max(np.abs(residual)) < 2e-5


def test_logistic_faer_grouped_fits_are_independent():
    rng = np.random.default_rng(13)
    x = rng.normal(size=256)
    y = (rng.random(256) < expit(0.7 * x)).astype(float)
    frame = pl.DataFrame({"x": x, "y": y, "group": np.arange(256) % 4})
    expression = pds.logistic_reg(
        "x", target="y", l1_reg=0.03, l2_reg=0.1, tol=1e-8, max_iter=500
    ).alias("weights")
    grouped = frame.group_by("group").agg(expression)
    for group, weights in grouped.iter_rows():
        expected = frame.filter(pl.col("group") == group).select(expression).item().to_numpy()
        np.testing.assert_allclose(weights[0], expected, atol=1e-10, rtol=1e-10)
