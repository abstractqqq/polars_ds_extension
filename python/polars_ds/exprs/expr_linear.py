"""Linear Regression Related Expressions in Polars."""

from __future__ import annotations

import math
import warnings
from typing import Any, List, Literal

import polars as pl

import polars_ds.config as cfg
from polars_ds._polars_ds import _lin_reg_fill_value
from polars_ds._utils import pl_plugin

# Internal dependencies
from polars_ds.typing import LRSolverMethods, NullPolicy

__all__ = [
    "lin_reg",
    "quantile_reg",
    "lin_reg_w_rcond",
    "simple_lin_reg",
    "recursive_lin_reg",
    "rolling_lin_reg",
    "rolling_lin_reg_1d",
    "lin_reg_report",
    "logistic_reg",
]


# Older versions reject packed inputs in `over` and nest the coefficients in `group_by`
_PACK_GROUPS = tuple(int(v) for v in pl.__version__.split(".")[:2]) >= (1, 28)


# Despite the typing requirements in the function signatures, we allow some slack
# by accepting the most common Series/Array types.
def lr_formula(s: Any) -> pl.Expr:
    if isinstance(s, str):
        return pl.sql_expr(s).alias(s)
    elif isinstance(s, pl.Series):
        return pl.lit(s)
    elif isinstance(s, pl.Expr):
        return s
    elif hasattr(s, "__array__"):
        return pl.lit(pl.Series(values=s.__array__()))
    else:
        raise ValueError("input can only be str or polars expression")


def _lin_reg_predictors(x, dtype, null_policy):
    """Build host-side casts/fills; retain the policy for Rust target handling."""
    predictors = [lr_formula(z) for z in x]
    if not isinstance(null_policy, str):
        return predictors
    value = _lin_reg_fill_value(null_policy, dtype == pl.Float64)
    if value is None:
        # Named non-fill policies and invalid strings retain runtime validation.
        return predictors
    fill = pl.lit(value).cast(dtype)
    return [expr.cast(dtype).fill_null(fill) for expr in predictors]


def _lin_reg_skip_inputs(columns, dtype):
    """Filter model inputs together; the host can CSE the shared row predicate."""
    keep = pl.all_horizontal([column.is_not_null() for column in columns])
    # Filter before casting so discarded rows do not need conversion. Include
    # weights in the same selection to keep every solver input aligned.
    return [column.filter(keep).cast(dtype) for column in columns], keep


def _lin_reg_restore_predictions(result, keep, dtype):
    """Restore predictions to original row positions within each query group."""
    indices = pl.when(keep).then(keep.cum_sum().cast(pl.Int64) - 1).otherwise(None)
    # Taking a null index makes the whole struct null. Preserve the previous
    # output contract: a valid struct whose pred/resid fields are both null.
    missing = pl.struct(
        pl.lit(None, dtype=dtype).alias("pred"),
        pl.lit(None, dtype=dtype).alias("resid"),
    )
    return result.gather(indices).fill_null(missing)


def quantile_reg(
    *x: str | pl.Expr,
    target: str | pl.Expr,
    quantile: float = 0.5,
    add_bias: bool = False,
    return_pred: bool = False,
    tol: float = 1e-6,
    max_iter: int = 10_000,
    null_policy: NullPolicy = "skip",
) -> pl.Expr:
    """
    Fit a single-target, non-rolling linear quantile regression in Float64.

    Minimizes the mean pinball loss of ``target - prediction``. At quantile 0.5
    this is median (least absolute deviation) regression. Uses iteratively
    reweighted least squares with QR solves; no regularization or weights.

    Parameters
    ----------
    x
        Predictors, in coefficient order. May be empty for an intercept-only fit
        when ``add_bias=True``. The design must have full column rank.
    target
        One target column or expression.
    quantile
        Desired conditional quantile, strictly between zero and one.
    add_bias
        Append an intercept as the last coefficient.
    return_pred
        If false, return a scalar List(Float64) named ``coeffs``. If true, return
        a row-aligned struct named ``quantile_pred`` with Float64 fields ``pred``
        and ``resid``. Rows removed by the null policy have null outputs.
    tol
        Positive numerical primal-dual gap tolerance. The mean loss gap is at
        most ``tol * (max(abs(target)) + mean_pinball_loss)`` (use 1 for an
        all-zero target), up to floating-point error. This is an objective
        tolerance, not a guarantee on coefficient accuracy in non-unique fits.
    max_iter
        Maximum IRLS updates. Raises ComputeError if the gap has not converged;
        extreme quantiles or poorly conditioned data may need more iterations.
    null_policy
        ``"skip"`` drops rows with any null. ``"raise"`` rejects nulls.
        ``"zero"``, ``"one"`` or a numeric string fills null predictors and drops
        null targets. ``"ignore"`` requires no nulls. NaN and infinity remaining
        after null handling are rejected. Empty or rank-deficient fits raise
        ComputeError, including within groups.

    Examples
    --------
    >>> df = pl.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [1.0, 3.0, 5.0, 7.0]})
    >>> df.select(pds.quantile_reg("x", target="y", add_bias=True))  # doctest: +SKIP
    >>> df.group_by("group").agg(  # doctest: +SKIP
    ...     pds.quantile_reg("x", target="y", quantile=0.9, add_bias=True)
    ... )

    Notes
    -----
    See the Linear Regression as Polars Expr documentation for the smoothed
    majorization-minimization surrogate and numerical dual-gap stopping rule.
    Different solvers may return different coefficients when the optimum is
    non-unique; compare their pinball losses instead.
    """
    if not isinstance(target, (str, pl.Expr)):
        raise ValueError("target must be a single column name or expression")
    if not x and not add_bias:
        raise ValueError("at least one predictor or add_bias=True is required")
    if not math.isfinite(quantile) or not 0 < quantile < 1:
        raise ValueError("quantile must be finite and strictly between 0 and 1")
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer")
    inputs = [lr_formula(target).cast(pl.Float64)]
    inputs.extend(lr_formula(value).cast(pl.Float64) for value in x)
    return pl_plugin(
        symbol="pl_quantile_pred" if return_pred else "pl_quantile_coeffs",
        args=inputs,
        kwargs={
            "quantile": quantile,
            "bias": add_bias,
            "null_policy": null_policy,
            "tol": tol,
            "max_iter": max_iter,
        },
        returns_scalar=not return_pred,
        pass_name_to_apply=True,
    ).alias("quantile_pred" if return_pred else "coeffs")


def simple_lin_reg(
    x: str | pl.Expr,
    target: str | pl.Expr,
    add_bias: bool = False,
    weights: str | pl.Expr | None = None,
    return_pred: bool = False,
) -> pl.Expr:
    """
    Simple least square with 1 predictive variable and 1 target.

    Parameters
    ----------
    x
        The variables used to predict target
    target
        The target variable
    add_bias
        Whether to add a bias term
    weights
        Whether to perform a weighted linear regression or not.
    return_pred
        If true, return prediction and residue. If false, return coefficients. Note that
        for coefficients, it reduces to one output (like max/min), but for predictions and
        residue, it will return the same number of rows as in input.
    """
    # No test. All formula here are mathematically correct.
    xx = lr_formula(x)
    yy = lr_formula(target)
    if add_bias:
        if weights is None:
            x_mean = xx.mean()
            y_mean = yy.mean()
            beta = (xx - x_mean).dot(yy - y_mean) / (xx - x_mean).dot(xx - x_mean)
            alpha = y_mean - beta * x_mean
        else:
            w = lr_formula(weights)
            w_sum = w.sum()
            x_wmean = w.dot(xx) / w_sum
            y_wmean = w.dot(yy) / w_sum
            beta = w.dot((xx - x_wmean) * (yy - y_wmean)) / (w.dot((xx - x_wmean).pow(2)))
            alpha = y_wmean - beta * x_wmean

        if return_pred:
            return pl.struct(pred=beta * xx + alpha, resid=yy - (beta * xx + alpha)).alias(
                "lr_pred"
            )
        else:
            return (beta.append(alpha)).implode().alias("coeffs")
    else:
        if weights is None:
            beta = xx.dot(yy) / xx.dot(xx)
        else:
            w = lr_formula(weights)
            beta = w.dot(xx * yy) / w.dot(xx.pow(2))

        if return_pred:
            return pl.struct(pred=beta * xx, resid=yy - (beta * xx)).alias("lr_pred")
        else:
            return beta.implode().alias("coeffs")


def lin_reg(
    *x: str | pl.Expr,
    target: str | pl.Expr | List[str | pl.Expr],
    add_bias: bool = False,
    weights: str | pl.Expr | None = None,
    return_pred: bool = False,
    l1_reg: float = 0.0,
    l2_reg: float = 0.0,
    tol: float = 1e-5,
    solver: LRSolverMethods = "qr",
    max_iter: int = 200,
    null_policy: NullPolicy = "skip",
    positive: bool = False,
    singular_x_tol: float | None = None,
    par_groups: bool = False,
) -> pl.Expr:
    """
    Computes linear regression solution to the equation Ax = y where y is the target (or multiple targets).
    If l1_reg is > 0, then this performs Lasso regression. If l2_reg is > 0, this performs Ridge regression.
    If both are > 0, then this is elastic net regression. If none of the cases above is true, as is the default case,
    then a normal regression will be performed.

    If add_bias is true, it will be the last coefficient in the output and output will have len(variables) + 1.

    If you only want to do simple linear regression (one predictive x variable and one target) and null policy doesn't
    matter, then `simple_lin_reg` is a faster alternative.

    Parameters
    ----------
    x
        The variables used to predict target
    target
        The target variable, or a list of targets for a multi-target linear regression
    add_bias
        Whether to add a bias term
    weights
        Whether to perform a weighted linear regression or not. If this is weighted, then it will ignore
        l1_reg or l2_reg parameters. This doesn't work if this is multi-target.
    return_pred
        If true, return prediction and residue. If false, return coefficients. Note that
        for coefficients, it reduces to one output (like max/min), but for predictions and
        residue, it will return the same number of rows as in input.
    l1_reg
        Regularization factor for Lasso. This is ignored if this is multi-target.
    l2_reg
        Regularization factor for Ridge.
    tol
        For Lasso or elastic net regression, if maximum coordinate update is < tol, the algorithm is considered
        to have converged. If not, it will run for at most 2000 iterations. This doesn't work if this is multi-target.
    solver
        Only applies when this is normal or l2 regression. One of ['svd', 'qr'].
        Both 'svd' and 'qr' can handle rank deficient cases relatively well.
    max_iter
        Only used for Non-negative or Elastic net regression. The max iteration for the algorithm.
    null_policy: Literal['raise', 'skip', 'zero', 'one', 'ignore']
        One of options shown here, but you can also pass in any numeric string. E.g you may pass '1.25' to
        fill nulls with 1.25. If the string cannot be converted to a float, an error will be thrown.
        For single-target fill policies, rows with null targets are dropped; only predictors are filled.
        Predictor casts and fills execute as host Polars expressions before the plugin.
        For single-target `skip`, the host filters rows with nulls in any predictor, target or supplied
        weight, then casts the retained values. Prediction/residual rows are restored to their original
        positions with null fields for skipped rows. NaNs are not excluded by `skip`.
        Rust retains target-null filtering for fill policies. If this is multi-target,
        fill will fail if there are nulls in any of the targets.
    positive
        If true, this will perform non-negative linear regression. Not used in multi-target case.
    singular_x_tol
        Rank-deficiency gate for ordinary/ridge regression (solver in ['svd', 'qr', 'cholesky'];
        not used for non-negative, lasso or elastic net). Lets degenerate designs (perfectly
        collinear regressors, near-constant windows) return null instead of an arbitrary min-norm
        or explosive coefficient vector — useful for per-group fits, e.g.
        `group_by(...).agg(lin_reg(...))`. The gate fires when the relative determinant
        `|det(XᵀX)| / Π diag(XᵀX) <= singular_x_tol`, a scale-invariant rank check. The metric
        is evaluated in log-space (overflow-safe) and reuses the solver's own factorization;
        a non-positive `diag(XᵀX)` (zero-variance column) is always gated. The default (`None`)
        is dtype-aware — `1e-12` for f64 and `1e-6` for f32, since f32 cannot resolve a relative
        determinant below its machine epsilon (~1e-7). Pass `0.0` to disable the gate entirely
        (restoring the pre-gate behavior of always returning a finite solution).
    par_groups
        If true, fit the groups of `group_by(...).agg(...)` or `over(...)` in parallel. By default,
        Polars fits one group at a time. This can be much faster with many small groups, but slower
        and heavier on CPU and memory with a few large groups or a single fit, so time it on your
        own data. It is ignored for multi-target regression and on Polars older than 1.28. For many
        small groups with several targets, one `lin_reg` per target with `par_groups=True` can be
        much faster than a single multi-target call.
    """

    if cfg.LIN_REG_EXPR_F64:
        dtype = pl.Float64
    else:
        dtype = pl.Float32

    if singular_x_tol is None:
        # f32 can't resolve below ~machine eps (1e-7); use a coarser singular floor.
        singular_x_tol = 1e-12 if cfg.LIN_REG_EXPR_F64 else 1e-6

    if isinstance(target, list):
        n_targets = len(target)
        if n_targets == 0:
            raise ValueError("'target' list cannot be empty")
        elif n_targets == 1:
            return lin_reg(
                *x,
                target=target[0],
                add_bias=add_bias,
                weights=weights,
                return_pred=return_pred,
                l1_reg=l1_reg,
                l2_reg=l2_reg,
                tol=tol,
                solver=solver,
                null_policy=null_policy,
                singular_x_tol=singular_x_tol,
                par_groups=par_groups,
            )
        else:
            cols = [lr_formula(t).alias(f"target_{i}").cast(dtype) for i, t in enumerate(target)]
            multi_target_lr_kwargs = {
                "bias": add_bias,
                "null_policy": null_policy,
                "solver": solver,
                "last_target_idx": n_targets,
                "l2_reg": l2_reg,
                "singular_x_tol": singular_x_tol,
            }
            cols.extend(_lin_reg_predictors(x, dtype, null_policy))
            if return_pred:
                return pl_plugin(
                    symbol=cfg._which_lin_reg("pl_lr_multi_pred"),
                    args=cols,
                    kwargs=multi_target_lr_kwargs,
                    pass_name_to_apply=True,
                ).alias("lr_pred")
            else:
                return pl_plugin(
                    symbol=cfg._which_lin_reg("pl_lr_multi"),
                    args=cols,
                    kwargs=multi_target_lr_kwargs,
                    returns_scalar=True,
                    pass_name_to_apply=True,
                ).alias("coeffs")
    else:
        if max_iter <= 0:
            raise ValueError("'max_iter' must be positive")

        weighted = weights is not None
        lr_kwargs = {
            "bias": add_bias,
            "null_policy": null_policy,
            "l1_reg": l1_reg,
            "l2_reg": l2_reg,
            "solver": solver,
            "tol": tol,
            "max_iter": max_iter,
            "weighted": weighted,
            "positive": positive,
            "singular_x_tol": singular_x_tol,
        }

        pack = par_groups and _PACK_GROUPS
        keep = None
        if isinstance(null_policy, str) and null_policy.lower() == "skip":
            raw = [lr_formula(target), *[lr_formula(z) for z in x]]
            if weighted:
                raw.insert(0, lr_formula(weights))
            if not pack or weighted or not return_pred:
                cols, keep = _lin_reg_skip_inputs(raw, dtype)
            else:
                # Restoring skipped rows here is slow with many groups, so Rust skips them.
                # Null them before casting, so that their values need no conversion.
                complete = pl.all_horizontal([col.is_not_null() for col in raw])
                cols = [pl.when(complete).then(col).cast(dtype) for col in raw]
        else:
            if weighted:
                cols = [lr_formula(weights).cast(dtype), lr_formula(target).cast(dtype)]
            else:
                cols = [lr_formula(target).cast(dtype)]
            cols.extend(_lin_reg_predictors(x, dtype, null_policy))

        # Polars calls a plugin once per group. With each column packed into one list per group,
        # the regression is elementwise: one call gets all groups and fits them in parallel.
        if pack:
            cols = [col.implode() for col in cols]
        if return_pred:
            result = pl_plugin(
                symbol=cfg._which_lin_reg("pl_lr_pred"),
                args=cols,
                kwargs=lr_kwargs,
                is_elementwise=pack,
                pass_name_to_apply=True,
            )
            if pack:
                result = result.explode()
            if keep is not None:
                result = _lin_reg_restore_predictions(result, keep, dtype)
            return result.alias("lr_pred")
        else:
            return pl_plugin(
                symbol=cfg._which_lin_reg("pl_lr"),
                args=cols,
                kwargs=lr_kwargs,
                is_elementwise=pack,
                returns_scalar=not pack,
                pass_name_to_apply=True,
            ).alias("coeffs")


def logistic_reg(
    *x: str | pl.Expr,
    target: str | pl.Expr,
    add_bias: bool = True,
    l1_reg: float = 0.0,
    l2_reg: float = 0.0,
    tol: float = 1e-5,
    max_iter: int = 200,
    null_policy: NullPolicy = "skip",
    return_pred: bool = False,
) -> pl.Expr:
    """
    Fits a logistic regression and returns the coefficients. This uses the L-BFGS algorithm as the solver.
    This does a data copy internally.

    Only supports binary target and the target must be 0s and 1s and the user must ensure this. Otherwise,
    the output will be nonsensical.

    If add_bias is true and return_pred is False, the bias term will be the last coefficient in the output
    and output will have len(variables) + 1.

    Note: This is meant to be a quick logistic regression check and will not persist the model. You have to
    manually save the coefficients elsewhere.

    Parameters
    ----------
    x
        The variables used to predict target
    target
        The target variable, or a list of targets for a multi-target linear regression
    add_bias
        Whether to add a bias term
    l1_reg
        L1 regularization term. If this is > 0, it will switch to OWL-QN method.
    l2_reg
        L2 regularization factor.
    null_policy: Literal['raise', 'skip', 'zero', 'one', 'ignore']
        One of options shown here, but you can also pass in any numeric string. E.g you may pass '1.25' to
        fill nulls with 1.25. If the string cannot be converted to a float, an error will be thrown. Note: if
        the target column has null, the rows with nulls will always be dropped. Null-fill only applies to non-target
        columns.
    tol
        The algorithm stops if the norm of the gradient is < tol.
    max_iter
        Max iter for the algorithm.
    return_pred
        If true, this will return a column of predicted probabilities. If false, this will return
        the coefficients.
    """
    if max_iter <= 0:
        raise ValueError("'max_iter' must be positive")

    lr_kwargs = {
        "bias": add_bias,
        "null_policy": null_policy,
        "l1_reg": l1_reg,
        "l2_reg": l2_reg,
        "solver": "",
        "tol": abs(tol),
        "max_iter": max_iter,
    }
    cols = [lr_formula(target).cast(pl.Float64)]
    cols.extend(lr_formula(z) for z in x)
    if return_pred:
        return pl_plugin(
            symbol="pl_logistic_pred",
            args=cols,
            kwargs=lr_kwargs,
            pass_name_to_apply=True,
        ).alias("__pred__")
    else:
        return pl_plugin(
            symbol="pl_logistic_coeffs",
            args=cols,
            kwargs=lr_kwargs,
            pass_name_to_apply=True,
        ).alias("__coeffs__")


def lin_reg_w_rcond(
    *x: str | pl.Expr,
    target: str | pl.Expr,
    add_bias: bool = False,
    rcond: float = 0.0,
    l2_reg: float = 0.0,
    null_policy: NullPolicy = "raise",
    stable: bool = False,
) -> pl.Expr:
    """
    Compute truncated-SVD least squares, returning coefficients and singular values.

    By default, SVD is applied to X.T @ X for speed. With ``stable=True``,
    Householder QR followed by SVD avoids forming X.T @ X, improving numerical
    stability for ill-conditioned predictors at a higher runtime cost. The stable
    path uses Float64 workspaces, retains the configured output precision, and
    requires finite inputs after null handling.

    Singular values at or below ``rcond * max(singular_values)`` are discarded.
    The returned ``singular_values`` are before truncation; the default path
    estimates them from X.T @ X. Coefficients follow predictor order, with the
    optional intercept last. For Ridge, the spectrum corresponds to the augmented
    design [X; sqrt(l2_reg) D], where D excludes the intercept from the penalty.

    Parameters
    ----------
    x
        The variables used to predict target
    target
        The target variable
    add_bias
        Whether to add a bias term
    rcond
        Cut-off ratio for small singular values, with a minimum of machine
        precision times MAX(M,N). M and N are the original design dimensions
        after null handling, including the intercept. QR reduction and Ridge
        augmentation do not change this minimum.
    l2_reg
        The L2 regularization factor. If this is > 0, then a Ridge regression will be performed.
    null_policy: Literal['raise', 'skip', 'zero', 'one', 'ignore']
        One of options shown here, but you can also pass in any numeric string. E.g you may pass '1.25' to
        fill nulls with 1.25. If the string cannot be converted to a float, an error will be thrown. Note: if
        the target column has null, the rows with nulls will always be dropped. Null-fill only applies to non-target
        columns.
    stable
        Use QR followed by SVD instead of the faster normal-equations solver.
        Defaults to False.
    """
    if cfg.LIN_REG_EXPR_F64:
        dtype = pl.Float64
    else:
        dtype = pl.Float32

    cols = [lr_formula(target).cast(dtype)]
    cols.extend(lr_formula(z) for z in x)
    lr_kwargs = {
        "bias": add_bias,
        "null_policy": null_policy,
        "l1_reg": 0.0,
        "l2_reg": l2_reg,
        "solver": "",
        "tol": abs(rcond),
        "stable": stable,
    }
    return pl_plugin(
        symbol=cfg._which_lin_reg("pl_lr_w_rcond"),
        args=cols,
        kwargs=lr_kwargs,
        pass_name_to_apply=True,
    )


def recursive_lin_reg(
    *x: str | pl.Expr,
    target: str | pl.Expr,
    start_with: int,
    add_bias: bool = False,
    l2_reg: float = 0.0,
    null_policy: NullPolicy = "raise",
) -> pl.Expr:
    """
    Using the first `start_with` rows of data as basis, start computing the least square solutions
    by updating the betas per row. A prediction for that row will also be included in the output.
    This uses the famous Sherman-Morrison-Woodbury Formula under the hood.

    Note: You have to be careful about the order of data when using this in aggregation contexts.

    Parameters
    ----------
    x:
        The variables used to predict target
    target:
        The target variable
    start_with:
        Must be >= 1. You `start_with` n rows of data to train the first linear regression. If `start_with` = N,
        the first N-1 rows will be null. If you start with N < # features, result will be numerically very
        unstable and potentially wrong.
    add_bias
        Whether to add a bias term
    l2_reg
        The L2 regularization factor. If this is > 0, then a Ridge regression will be performed.
    null_policy: Literal['raise', 'skip', 'zero', 'one', 'ignore']
        One of options shown here, but you can also pass in any numeric string. E.g you may pass '1.25' to
        fill nulls with 1.25. If the string cannot be converted to a float, an error will be thrown. Note: if
        the target column has null, the rows with nulls will always be dropped. Null-fill only applies to non-target
        columns. If null_policy is `skip` or `fill`, and nulls exist, it will keep skipping until we have
        scanned `start_at` many valid rows. And if subsequently we get a row with null values, then null will
        be returned for that row.
    """

    if cfg.LIN_REG_EXPR_F64:
        dtype = pl.Float64
    else:
        dtype = pl.Float32

    if start_with < 1:
        raise ValueError("recursive linear regression requires at least 1 row")

    cols = [lr_formula(target).cast(dtype)]
    features = [lr_formula(z) for z in x]
    if len(features) > start_with:
        warnings.warn(
            "# features > number of rows for the initial fit. Outputs may be off.", stacklevel=2
        )

    cols.extend(features)
    kwargs = {
        "null_policy": null_policy,
        "n": start_with,
        "bias": add_bias,
        "lambda": abs(l2_reg),
        "min_size": 0,  # Not used for recursive
    }
    return pl_plugin(
        symbol=cfg._which_lin_reg("pl_recursive_lr"),
        args=cols,
        kwargs=kwargs,
        pass_name_to_apply=True,
    )


def rolling_lin_reg(
    *x: str | pl.Expr,
    target: str | pl.Expr,
    window_size: int,
    add_bias: bool = False,
    l2_reg: float = 0.0,
    min_valid_rows: int | None = None,
    null_policy: NullPolicy = "raise",
    half_life: float | None = None,
) -> pl.Expr:
    """
    Using every `window_size` rows of data as feature matrix, and computes least square solutions
    by rolling the window. A prediction for that row will also be included in the output.
    Without exponential weighting, this uses the Sherman-Morrison-Woodbury formula.
    With `half_life`, it updates weighted cross-products with periodic rebuilding.

    Input order is preserved. Sort data before applying the expression in grouped contexts.

    Parameters
    ----------
    x
        The variables used to predict target
    target
        The target variable
    window_size
        Must be >= 2. Window size for the rolling regression
    add_bias
        Whether to add a bias term
    l2_reg
        The L2 regularization factor. If this is > 0, then a Ridge regression will be performed.
    min_valid_rows
        Minimum number of valid rows to evaluate the model. This is only used when null policy is `skip`. E.g.
        if there are nulls in the windows, the window must have at least `min_valid_rows` valid rows in order to
        produce a result. Otherwise, null will be returned.
    null_policy: Literal['raise', 'skip', 'zero', 'one', 'ignore']
        One of options shown here, but you can also pass in any numeric string. E.g you may pass '1.25' to
        fill nulls with 1.25. If the string cannot be converted to a float, an error will be thrown. Note: For
        rolling linear regression, null-fill only works when target doesn't have nulls, and WILL NOT drop rows where the
        target is null.
    half_life
        Optional positive, finite half-life for exponentially weighted least squares.
        Measured in original row positions within each group. An observation of age
        `a` has weight `2 ** (-a / half_life)`. Only the last `window_size` rows,
        including the current row, contribute. `None` preserves the existing behavior.
        Exponential weighting currently requires `l2_reg=0` and `null_policy` equal
        to 'skip' or 'raise'; unsupported combinations raise ValueError.

    Notes
    -----
    With exponential weighting, 'skip' excludes a row if any predictor or target is
    null, NaN or infinite, while retaining its window position and age. 'raise'
    rejects any such row, including during warm-up. A fit requires at least
    `min_valid_rows` valid observations and enough independent observations for all
    coefficients, including the intercept. With `min_valid_rows=None`, the default
    is the number of predictors (at least one). The first `window_size - 1` rows
    always have null fields; a smaller minimum does not enable partial windows.
    Empty inputs return empty outputs, and groups shorter than the window return
    only null fields. Sorting is the caller's responsibility; each group is independent.

    Output remains a struct with `coeffs` (intercept last) and `pred`. Insufficient or
    numerically degenerate windows have null fields and can recover in later windows.
    A missing current target does not prevent prediction when current predictors are
    valid. Any invalid current predictor makes `pred` null. The prediction uses the
    current window's coefficients, including the current target when it is valid.

    Accumulation, solving and outputs follow `LIN_REG_EXPR_F64`. As in `lin_reg`, a relative Gram determinant
    at or below 1e-12 (Float64) or 1e-6 (Float32) is treated as numerically degenerate.
    Weights are normalized to the newest valid observation to avoid underflow
    during missing stretches. Extremely small half-lives can still underflow
    older weights relative to newer valid observations. See `maths/rolling_ewls.md`
    in the repository for the recurrence, numerical safeguards and complexity.

    Examples
    --------
    >>> panel.sort(["asset", "date"]).with_columns(  # doctest: +SKIP
    ...     rolling_lin_reg(
    ...         "market_return",
    ...         target="stock_return",
    ...         window_size=504,
    ...         half_life=126.0,
    ...         min_valid_rows=126,
    ...         add_bias=True,
    ...         null_policy="skip",
    ...     )
    ...     .over("asset")
    ...     .alias("fit")
    ... )
    """

    if cfg.LIN_REG_EXPR_F64:
        dtype = pl.Float64
    else:
        dtype = pl.Float32

    if window_size < 2:
        raise ValueError("'window_size' must be >= 2")

    if half_life is not None:
        if not math.isfinite(half_life) or half_life <= 0:
            raise ValueError("'half_life' must be positive and finite")
        if l2_reg != 0:
            raise ValueError("exponentially weighted rolling regression requires l2_reg=0")
        if null_policy.lower() not in ("skip", "raise"):
            raise ValueError("rolling ewls supports only null_policy='skip' or 'raise'")
        if min_valid_rows is not None and not 1 <= min_valid_rows <= window_size:
            raise ValueError("rolling ewls requires 1 <= min_valid_rows <= window_size")
        if not x and not add_bias:
            raise ValueError("rolling ewls requires a predictor or an intercept")

        if len(x) == 1 and add_bias and null_policy.lower() == "skip":
            return rolling_lin_reg_1d(
                x[0],
                target=target,
                window_size=window_size,
                half_life=half_life,
                min_valid_rows=min_valid_rows,
            )

    cols = [lr_formula(target).cast(dtype)]
    features = [lr_formula(z) for z in x]
    if len(features) > window_size:
        raise ValueError("number of samples must be greater than or equal to number of features")

    if min_valid_rows is None:
        min_size = min(len(features), window_size)
    else:
        if min_valid_rows < len(features):
            warnings.warn(
                "# features > min_window_size. Linear regression may not always be well-defined.",
                stacklevel=2,
            )
        min_size = min_valid_rows

    cols.extend(features)
    kwargs = {
        "null_policy": null_policy,
        "n": window_size,
        "bias": add_bias,
        "lambda": abs(l2_reg),
        "min_size": min_size,
    }
    if half_life is not None:
        kwargs["half_life"] = float(half_life)
        kwargs["min_size"] = max(1, min_size)
    return pl_plugin(
        symbol=cfg._which_lin_reg("pl_rolling_lr"),
        args=cols,
        kwargs=kwargs,
        pass_name_to_apply=True,
    )


def rolling_lin_reg_1d(
    x: str | pl.Expr,
    *,
    target: str | pl.Expr,
    window_size: int,
    half_life: float,
    min_valid_rows: int | None = None,
) -> pl.Expr:
    """Exponentially weighted rolling regression for one predictor and an intercept.

    This specialized implementation maintains finite-window weighted statistics
    and solves the two coefficients with scalar Cholesky steps. Statistics are
    rebuilt periodically and after unstable removals, so expired extreme values
    do not contaminate later windows. Apply ``.over(...)`` to the returned
    expression after sorting each group into the intended rolling order.

    Rows where either input is null, NaN or infinite are excluded from the fit but
    retain their position and age in the window. The first ``window_size - 1``
    outputs are null. A missing current target does not prevent prediction, while
    an invalid current predictor makes the prediction null.

    Computation follows ``LIN_REG_EXPR_F64``. Weights are normalized to the newest
    valid observation to preserve identifiable fits through long missing tails.
    A nonfinite prediction is returned as null even when the coefficients are finite.

    The output is a struct with ``coeffs`` (slope followed by intercept) and
    ``pred``, matching :func:`rolling_lin_reg`. This path deliberately supports
    only the one-predictor, intercept, exponentially weighted ``skip`` case.

    Parameters
    ----------
    x
        The single predictor.
    target
        The target variable.
    window_size
        Number of original row positions in each rolling window. Must be at least 2.
    half_life
        Positive, finite exponential-weight half-life, measured in row positions.
    min_valid_rows
        Minimum valid observations required. Defaults to 2.

    Examples
    --------
    >>> panel.sort(["asset", "date"]).with_columns(  # doctest: +SKIP
    ...     rolling_lin_reg_1d(
    ...         "market_return",
    ...         target="stock_return",
    ...         window_size=504,
    ...         half_life=126.0,
    ...         min_valid_rows=126,
    ...     )
    ...     .over("asset")
    ...     .alias("fit")
    ... )
    """
    if window_size < 2:
        raise ValueError("'window_size' must be >= 2")
    if not math.isfinite(half_life) or half_life <= 0:
        raise ValueError("'half_life' must be positive and finite")
    if min_valid_rows is None:
        min_valid_rows = 2
    if not 1 <= min_valid_rows <= window_size:
        raise ValueError("'min_valid_rows' must be between 1 and 'window_size'")

    kwargs = {
        "null_policy": "skip",
        "n": window_size,
        "bias": True,
        "lambda": 0.0,
        "min_size": min_valid_rows,
        "half_life": float(half_life),
    }
    dtype = pl.Float64 if cfg.LIN_REG_EXPR_F64 else pl.Float32
    return pl_plugin(
        symbol=cfg._which_lin_reg("pl_rolling_lr_1d_expr"),
        args=[lr_formula(target).cast(dtype), lr_formula(x).cast(dtype)],
        kwargs=kwargs,
        pass_name_to_apply=True,
    )


def lin_reg_report(
    *x: str | pl.Expr,
    target: str | pl.Expr,
    weights: str | pl.Expr | None = None,
    add_bias: bool = False,
    null_policy: NullPolicy = "raise",
    std_err: Literal["se", "hc0", "hc1", "hc2", "hc3"] = "se",
) -> pl.Expr:
    """
    Creates an ordinary least square report with more stats about each coefficient.

    Note: if columns are not linearly independent, some numerical issue may occur. This uses
    the closed form solution to compute the least square report.

    Parameters
    ----------
    x
        The variables used to predict target
    target
        The target variable
    weights
        If not None, this will then compute the stats for a weights least square.
    add_bias
        Whether to add a bias term. If bias is added, it is always the last feature.
    null_policy: Literal['raise', 'skip', 'zero', 'one', 'ignore']
        One of options shown here, but you can also pass in any numeric string. E.g you may pass '1.25' to
        fill nulls with 1.25. If the string cannot be converted to a float, an error will be thrown. Note: if
        the target column has null, the rows with nulls will always be dropped. Null-fill only applies to non-target
        columns.
    std_err
        One of "se", "hc0", "hc1", "hc2", "hc3", where "se" means we compute the standard error
        under the assumption of homoskedasticity, and the hc options are different options for
        heteroskedasticity. The hc0-hc3 are called Heteroskedasticity-Consistent Standard Errors, and their
        formulas can be found here: https://jslsoc.sitehost.iu.edu/files_research/testing_tests/hccm/00TAS.pdf.
        This won't be used if weights are used (The author is not super familiar with the theory). If any other
        string is provided, it will default to "se".
    """

    lr_kwargs = {
        "bias": add_bias,
        "null_policy": null_policy,
        "l1_reg": 0.0,
        "l2_reg": 0.0,
        "solver": "qr",
        "tol": 0.0,
        "std_err": std_err.lower(),
    }

    if cfg.LIN_REG_EXPR_F64:
        dtype = pl.Float64
    else:
        dtype = pl.Float32

    t = lr_formula(target).cast(dtype)
    if weights is None:
        cols = [t.var(), t]
        cols.extend(lr_formula(z) for z in x)
        symbol = cfg._which_lin_reg("pl_lin_reg_report")
    else:
        w = lr_formula(weights)
        cols = [w.cast(dtype), t.var(), t]
        cols.extend(lr_formula(z) for z in x)
        symbol = cfg._which_lin_reg("pl_wls_report")

    return pl_plugin(
        symbol=symbol,
        args=cols,
        kwargs=lr_kwargs,
        changes_length=True,
        pass_name_to_apply=True,
    )
