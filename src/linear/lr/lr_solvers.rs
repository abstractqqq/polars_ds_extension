#![allow(non_snake_case)]
use crate::linear::lr::LRSolverMethods;
use crate::utils::parallelism::PARALLEL_MATMUL_THRESHOLD;
use faer::{linalg::solvers::Solve, mat::Mat, prelude::*, unzip, zip, Side};
use faer_traits::RealField;
use num_traits::Float;

// ---------------------
// --- The functions ---
// ---------------------

#[inline(always)]
fn get_xtx_with_lambda<T: RealField + Float>(x: MatRef<T>, lambda: T, add_bias: bool) -> Mat<T> {
    let ncols = x.ncols();
    let mut xtx = Mat::zeros(ncols, ncols);
    let par = if x.nrows() * x.ncols() < PARALLEL_MATMUL_THRESHOLD {
        Par::Seq
    } else {
        Par::rayon(0)
    };
    faer::linalg::matmul::matmul(
        xtx.as_mut(),
        faer::Accum::Replace,
        x.transpose(),
        x,
        T::one(),
        par,
    );
    // xtx + diagonal of lambda. If has bias, don't add to the last diagonal.
    let n1 = ncols.abs_diff(add_bias as usize);
    if lambda > T::zero() && n1 >= 1 {
        unsafe {
            xtx.get_mut_unchecked(0..n1, 0..n1)
                .diagonal_mut()
                .for_each_mut(|d| {
                    *d += lambda;
                });
        }
    }
    xtx
}

pub use super::rcond::faer_solve_lr_rcond_stable;

/// Least square that sets all singular values below threshold to 0.
/// Returns the coefficients and the singular values
#[inline(always)]
pub fn faer_solve_lr_rcond<T: RealField + Float>(
    x: MatRef<'_, T>,
    y: MatRef<T>,
    lambda: T,
    add_bias: bool,
    rcond: T,
) -> Result<(Mat<T>, Vec<T>), String> {
    let xtx = get_xtx_with_lambda(x, lambda, add_bias);
    // need work here
    match xtx.thin_svd() {
        Ok(svd) => {
            let s = svd.S().column_vector();
            let singular_values = s.iter().copied().map(T::sqrt).collect::<Vec<_>>();
            let n = singular_values.len();
            let max_singular_value = singular_values[0]; // at least 1.
                                                         // singular_values.iter().copied().fold(T::min_value(), T::max);
            let threshold = rcond * max_singular_value;
            // Reassociated right-to-left: V * (S^-1 .* (U^T * (X^T y))). Algebraically
            // identical to V * S^-1 * U^T * X^T * y but avoids the dense n x n S^-1 and
            // the k x n intermediate of the left-associative form (O(n*k) vs O(n*k^2)).
            let sinv: Vec<T> = s
                .iter()
                .copied()
                .map(|v| {
                    // rcond is defined in design singular-value units. Strict
                    // comparison also discards zero values when threshold is zero.
                    if v.sqrt() > threshold {
                        v.recip()
                    } else {
                        T::zero()
                    }
                })
                .collect();
            let mut z = svd.U().transpose() * build_xty(x, y); // n x yc
            let yc = z.ncols();
            // Safe: i < n == z.nrows(), j < yc == z.ncols().
            unsafe {
                for i in 0..n {
                    let si = sinv[i];
                    for j in 0..yc {
                        let cur = *z.get_mut_unchecked(i, j);
                        *z.get_mut_unchecked(i, j) = cur * si;
                    }
                }
            }
            let weights = svd.V() * z;
            Ok((weights, singular_values))
        }
        _ => Err("svd algorithm did not converge".to_string()),
    }
}

/// Builds X'y as an ncols x y.ncols() matrix, parallelizing the matmul above a threshold.
#[inline(always)]
fn build_xty<T: RealField + Float>(x: MatRef<T>, y: MatRef<T>) -> Mat<T> {
    let mut xty = Mat::zeros(x.ncols(), y.ncols());
    let par = if x.nrows() * y.ncols() < PARALLEL_MATMUL_THRESHOLD {
        Par::Seq
    } else {
        Par::rayon(0)
    };
    faer::linalg::matmul::matmul(
        xty.as_mut(),
        faer::Accum::Replace,
        x.transpose(),
        y,
        T::one(),
        par,
    );
    xty
}

/// Solves (X'X) b = X'y for b using the chosen factorization, falling back to QR.
#[inline(always)]
fn solve_xtx_xty<T: RealField + Float>(xtx: Mat<T>, xty: Mat<T>, how: LRSolverMethods) -> Mat<T> {
    match how {
        LRSolverMethods::SVD => match xtx.thin_svd() {
            Ok(svd) => svd.solve(xty),
            _ => xtx.col_piv_qr().solve(xty),
        },
        LRSolverMethods::Choleskey => match xtx.llt(Side::Lower) {
            Ok(llt) => llt.solve(xty),
            _ => xtx.col_piv_qr().solve(xty),
        },
        LRSolverMethods::QR => xtx.col_piv_qr().solve(xty),
    }
}

/// Returns the coefficients for lstsq with l2 (Ridge) regularization as a nrows x 1 matrix
/// If lambda is 0, then this is the regular lstsq
#[inline(always)]
pub fn faer_solve_lr<T: RealField + Float>(
    x: MatRef<T>,
    y: MatRef<T>,
    lambda: T,
    add_bias: bool,
    how: LRSolverMethods,
) -> Mat<T> {
    let xtx = get_xtx_with_lambda(x, lambda, add_bias);
    solve_xtx_xty(xtx, build_xty(x, y), how)
}

/// Σ ln(v) (or Σ ln|v|) over an iterator. A zero element yields -inf, which makes
/// the rank gate fire — no special-casing needed.
#[inline(always)]
fn sum_ln<T: RealField + Float>(vals: impl Iterator<Item = T>, abs: bool) -> T {
    vals.fold(T::zero(), |acc, v| {
        acc + if abs { v.abs().ln() } else { v.ln() }
    })
}

/// Like `faer_solve_lr` but returns `None` when the design is rank-deficient, i.e.
/// the relative determinant `|det(X'X)| / Π diag(X'X) <= tol`.
///
/// The metric is evaluated in log-space — `ln|det| - Σ ln(diag)` — which is
/// overflow-safe (the raw products overflow in f32 for a handful of large-scale
/// features) and reuses the factorization the solver already needs: `|det(X'X)|`
/// comes from the QR R diagonal / SVD singular values / Cholesky L diagonal, so no
/// separate `determinant()` factorization is performed. Degenerate groups skip the
/// X'y build and the solve entirely.
#[inline(always)]
pub fn faer_solve_lr_gated<T: RealField + Float>(
    x: MatRef<T>,
    y: MatRef<T>,
    lambda: T,
    add_bias: bool,
    how: LRSolverMethods,
    tol: T,
) -> Option<Mat<T>> {
    let xtx = get_xtx_with_lambda(x, lambda, add_bias);

    // Denominator Σ ln(diag(X'X)). A non-positive diagonal means a zero-variance
    // column -> degenerate design -> gate (also keeps ln() in the real domain).
    let mut ln_den = T::zero();
    for d in xtx.diagonal().column_vector().iter().copied() {
        if d <= T::zero() {
            return None;
        }
        ln_den = ln_den + d.ln();
    }
    let ln_tol = tol.ln();

    // ln(rel_det) = ln|det(X'X)| - Σ ln(diag). Gate when rel_det <= tol.
    match how {
        LRSolverMethods::QR => {
            let qr = xtx.col_piv_qr();
            let ln_det = sum_ln(qr.R().diagonal().column_vector().iter().copied(), true);
            if ln_det - ln_den <= ln_tol {
                return None;
            }
            Some(qr.solve(build_xty(x, y)))
        }
        LRSolverMethods::SVD => {
            // SVD failure -> treat as rank-deficient.
            let svd = xtx.thin_svd().ok()?;
            let ln_det = sum_ln(svd.S().column_vector().iter().copied(), false);
            if ln_det - ln_den <= ln_tol {
                return None;
            }
            Some(svd.solve(build_xty(x, y)))
        }
        LRSolverMethods::Choleskey => match xtx.llt(Side::Lower) {
            // Not positive-definite -> rank-deficient.
            Err(_) => None,
            Ok(llt) => {
                // det(X'X) = Π L_ii^2  ->  ln|det| = 2 Σ ln(L_ii).
                let s = sum_ln(llt.L().diagonal().column_vector().iter().copied(), false);
                if (s + s) - ln_den <= ln_tol {
                    return None;
                }
                Some(llt.solve(build_xty(x, y)))
            }
        },
    }
}

/// Solves the weighted least square with weights given by the user
#[inline(always)]
pub fn faer_weighted_lr<T: RealField>(
    x: MatRef<T>,
    y: MatRef<T>,
    w: &[T],
    how: LRSolverMethods,
) -> Mat<T> {
    let weights = faer::ColRef::from_slice(w);
    let w = weights.as_diagonal();

    let xt = x.transpose();
    let xtw = xt * w;
    let xtwx = &xtw * x;
    match how {
        LRSolverMethods::SVD => match xtwx.thin_svd() {
            Ok(svd) => svd.solve(xtw * y),
            Err(_) => xtwx.col_piv_qr().solve(xtw * y),
        },
        LRSolverMethods::Choleskey => match xtwx.llt(Side::Lower) {
            Ok(llt) => llt.solve(xtw * y),
            _ => xtwx.col_piv_qr().solve(xtw * y),
        },
        LRSolverMethods::QR => xtwx.col_piv_qr().solve(xtw * y),
    }
}

#[inline(always)]
fn soft_threshold_l1<T: Float>(z: T, lambda: T) -> T {
    z.signum() * (z.abs() - lambda).max(T::zero())
}

/// Computes Lasso / Elastic Regression coefficients by the use of Coordinate Descent.
/// The current stopping criterion is based on L Inf norm of the changes in the
/// coordinates. A better alternative might be the dual gap.
///
/// Reference:
/// https://xavierbourretsicotte.github.io/lasso_implementation.html
/// https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/coord-desc.pdf
/// https://github.com/minatosato/Lasso/blob/master/coordinate_descent_lasso.py
/// https://en.wikipedia.org/wiki/Lasso_(statistics)
#[inline(always)]
pub fn faer_coordinate_descent<T: RealField + Float>(
    x: MatRef<T>,
    y: MatRef<T>,
    l1_reg: T,
    l2_reg: T,
    add_bias: bool,
    tol: T,
    max_iter: usize,
    positive: bool,
) -> Mat<T> {
    // Replace this in the future? L-BFGS can do this too. Too much math that I cannot remember.

    let m = T::from(x.nrows()).unwrap();
    let ncols = x.ncols();
    let n1 = ncols.abs_diff(add_bias as usize);

    let lambda_l1 = m * l1_reg;

    let mut beta: Mat<T> = Mat::zeros(ncols, 1);
    let mut converge = false;

    let mut xty = Mat::zeros(ncols, 1);
    let par_xty = if x.nrows() * y.ncols() < PARALLEL_MATMUL_THRESHOLD {
        Par::Seq
    } else {
        Par::rayon(0)
    };
    faer::linalg::matmul::matmul(
        xty.as_mut(),
        faer::Accum::Replace,
        x.transpose(),
        y,
        T::one(),
        par_xty,
    );

    let mut xtx = Mat::zeros(ncols, ncols);
    let par_xtx = if x.nrows() * x.ncols() < PARALLEL_MATMUL_THRESHOLD {
        Par::Seq
    } else {
        Par::rayon(0)
    };
    faer::linalg::matmul::matmul(
        xtx.as_mut(),
        faer::Accum::Replace,
        x.transpose(),
        x,
        T::one(),
        par_xtx,
    );

    // Compute column squared l2 norms from xtx diagonal
    let norms = (0..ncols)
        .map(|j| *unsafe { xtx.get_unchecked(j, j) } + m * l2_reg)
        .collect::<Vec<_>>();

    // Precompute sums for bias update optimization
    let y_sum = y.col(0).sum();
    let col_sums = (0..n1).map(|j| x.col(j).sum()).collect::<Vec<_>>();

    // Random selection often leads to faster convergence?
    for _ in 0..max_iter {
        let mut max_change = T::zero();
        for j in 0..n1 {
            // temporary set beta(j, 0) to 0.
            // Safe. The index is valid and the value is initialized.
            let before = *unsafe { beta.get_unchecked(j, 0) };
            *unsafe { beta.get_mut_unchecked(j, 0) } = T::zero();

            // Compute dot product (X^T X * Beta)_j without allocating a 1x1 matrix.
            // Since X^T X is symmetric, col(j) is equivalent to row(j) but faster.
            let mut dot = T::zero();
            zip!(xtx.col(j), beta.col(0)).for_each(|unzip!(x_val, b_val)| {
                dot = dot + *x_val * *b_val;
            });
            let main_update = unsafe { *xty.get_unchecked(j, 0) - dot };

            // update beta(j, 0).
            let after = if positive && main_update < T::zero() {
                T::zero()
            } else {
                soft_threshold_l1(main_update, lambda_l1) / norms[j]
            };
            *unsafe { beta.get_mut_unchecked(j, 0) } = after;
            max_change = (after - before).abs().max(max_change);
        }
        // if add_bias, n1 = last index = ncols - 1 = column of bias. If add_bias is False, n = ncols
        // In positive case, there should be no positive constraint on the bias term
        if add_bias {
            // Precomputed sum optimization: ss = sum(y - X_no_bias * beta_no_bias) / m
            let mut dot_sums = T::zero();
            for j in 0..n1 {
                dot_sums = dot_sums + *unsafe { beta.get_unchecked(j, 0) } * col_sums[j];
            }
            let ss = (y_sum - dot_sums) / m;
            *unsafe { beta.get_mut_unchecked(n1, 0) } = ss;
        }
        // This stopping criterion is not perfect. There is something called a dual gap which
        // is better.
        converge = max_change < tol;
        if converge {
            break;
        }
    }

    if !converge {
        println!(
            "Lasso regression: Max number of iterations have passed and result hasn't converged."
        )
    }

    beta
}

/// Non-negative Lstsq. Returns the coefficients as a ncols x 1 faer matrix
/// Reference???
pub fn faer_nn_lr<T: RealField + Float>(
    x: MatRef<T>,
    y: MatRef<T>,
    add_bias: bool,
    tol: T,
    max_iter: usize,
) -> Mat<T> {
    // x: nrows x ncols
    let xtx: Mat<T> = x.transpose() * x;
    let mut beta: Mat<T> = Mat::zeros(x.ncols(), 1);
    // Initialize mu = -xty in-place to avoid allocation from Scale * Mat
    use crate::utils::parallelism::PARALLEL_MATMUL_THRESHOLD;
    let mut mu = Mat::zeros(x.ncols(), 1);
    let par = if x.nrows() * y.ncols() < PARALLEL_MATMUL_THRESHOLD {
        Par::Seq
    } else {
        Par::rayon(0)
    };
    faer::linalg::matmul::matmul(
        mu.as_mut(),
        faer::Accum::Replace,
        x.transpose(),
        y,
        T::one().neg(),
        par,
    );

    // safe, all indices are in valid range
    unsafe {
        for _ in 0..max_iter {
            let criterion1 = mu.col(0).iter().all(|c| *c >= -tol);
            let mut criterion2 = true;
            for j in 0..beta.nrows() {
                if *beta.get_unchecked(j, 0) > T::zero() {
                    criterion2 &= *mu.get_unchecked(j, 0) <= tol;
                }
            }

            if criterion1 && criterion2 {
                break;
            };

            for k in 0..x.ncols() {
                let beta_k = *beta.get_unchecked(k, 0);
                let mut update = beta_k - *mu.get_unchecked(k, 0) / *xtx.get_unchecked(k, k);
                if !add_bias || k < x.ncols() - 1 {
                    update = update.max(T::zero());
                } // No need for max with 0 if this is the bias term
                *beta.get_mut_unchecked(k, 0) = update;
                let x_diff = update - beta_k;
                // This is a vector update (AXPY). zip! performs this in-place,
                // whereas the + operator allocates a new matrix every time.
                zip!(mu.as_mut(), xtx.col(k).as_mat())
                    .for_each(|unzip!(m, x)| *m = *m + x_diff * *x);
            }
        }
    }
    beta
}
