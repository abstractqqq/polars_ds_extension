#[cfg(feature = "legacy")]
use argmin::legacy::core::{CostFunction, Executor, Gradient};
#[cfg(feature = "legacy")]
use argmin::legacy::solver::{linesearch::MoreThuenteLineSearch, quasinewton::LBFGS};
use argmin::Error;
use core::f64;
#[cfg(feature = "legacy")]
use faer::Scale;
use faer::{Mat, MatRef};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::Normal;
use std::f64::EPSILON;

#[inline(always)]
pub fn stable_sigmoid(x: f64) -> f64 {
    let abs_x = x.abs();
    let res = 1.0 / (1.0 + (-abs_x).exp());
    if x >= 0.0 {
        res
    } else {
        1.0 - res
    }
}

/// y: actual
/// z: predicted, before applying sigmoid
#[inline(always)]
pub fn stable_log_loss(y: f64, z: f64) -> f64 {
    z.max(0.0) - y * z + (1.0 + (-z.abs()).exp()).ln()
}

/// LogRegProblem
/// x: the matrix X, n rows x m cols.
/// y: the target. We use a slice to simplify some operations
/// add_bias: whether a bias term has been added or not. This will not add a column of 1s to x!
/// l2_reg: whether to add a l2 regularization term.
struct LogRegProblem<'a> {
    x: MatRef<'a, f64>, // Features. n x m
    y: MatRef<'a, f64>, // Labels (0 or 1). m x 1
    add_bias: bool,
    l2_reg: Option<f64>,
}

#[cfg(feature = "legacy")]
impl<'a> CostFunction for LogRegProblem<'a> {
    type Param = Mat<f64>; // Weights/coefficients
    type Output = f64;

    fn cost(&self, w: &Self::Param) -> Result<Self::Output, Error> {
        let m = self.y.nrows() as f64;
        let out = self.x * w; // predicted value before sigmoid
        let total_loss = self
            .y
            .col(0)
            .iter()
            .copied()
            .zip(out.col(0).iter().copied())
            .map(|(y, z)| stable_log_loss(y, z))
            .sum::<f64>();

        // last term is the bias
        match self.l2_reg {
            Some(lambda) => {
                let n_params = w.nrows() - self.add_bias as usize;
                // safe because the indices are within bounds
                let l2_penalty = unsafe {
                    w.get_unchecked(0..n_params, 0)
                        .iter()
                        .map(|x| x.powi(2))
                        .sum::<f64>()
                        * 0.5
                        * lambda
                };

                Ok(total_loss / m + l2_penalty)
            }
            None => Ok(total_loss / m),
        }
    }
}

#[cfg(feature = "legacy")]
impl<'a> Gradient for LogRegProblem<'a> {
    type Param = Mat<f64>;
    type Gradient = Mat<f64>;

    fn gradient(&self, w: &Self::Param) -> Result<Self::Gradient, Error> {
        let m = self.y.nrows() as f64;
        let mut diff = self.x * w;
        diff.col_as_slice_mut(0)
            .iter_mut()
            .for_each(|v| *v = stable_sigmoid(*v));
        diff = Scale(1.0 / m) * (diff - self.y);
        // Gradient of log loss: X^T * (y_hat - y) / m
        let mut grad = self.x.transpose() * diff;
        // If l2_reg, add lambda * w_i
        if let Some(lambda) = self.l2_reg {
            let n_params = w.nrows() - self.add_bias as usize;
            unsafe {
                (0..n_params).for_each(|i| {
                    *grad.get_mut_unchecked(i, 0) += lambda * *w.get_unchecked(i, 0);
                });
            }
        }
        Ok(grad)
    }
}

/// Solving logistic regression with faer. The bias (intercept) should already be added in x
#[cfg(feature = "legacy")]
pub fn faer_logistic_reg_legacy(
    x: MatRef<f64>,
    y: MatRef<f64>,
    add_bias: bool,
    l1_reg: Option<f64>,
    l2_reg: Option<f64>,
    tol: f64,
    max_iters: usize,
) -> Mat<f64> {
    // This seems very slow at this moment.
    let problem = LogRegProblem {
        x: x,
        y: y,
        add_bias: add_bias,
        l2_reg: l2_reg,
    };
    let normal = Normal::new(0.0, 0.01).unwrap();
    let mut rng = StdRng::seed_from_u64(42);
    // let w = Mat::full(x.ncols(), 1, 0.0);
    let w = Mat::from_fn(x.ncols(), 1, |_, _| rng.sample(normal));
    let nrows = w.nrows();

    let linesearch = MoreThuenteLineSearch::new();
    let mut solver = LBFGS::new(linesearch, 10)
        .with_tolerance_grad(EPSILON.sqrt().max(tol))
        .unwrap();

    if let Some(l1) = l1_reg {
        solver = solver.with_l1_regularization(l1.max(EPSILON)).unwrap();
    }

    let result = Executor::new(problem, solver)
        .configure(|state| state.param(w).max_iters(max_iters as u64))
        .run();

    match result {
        Ok(opt) => match opt.state.best_param {
            Some(best) => best,
            None => Mat::full(nrows, 1, f64::NAN),
        },
        Err(_) => Mat::full(nrows, 1, f64::NAN),
    }
}

/// Production logistic-regression entry point uses the buffer-reusing solver.
pub use faer_logistic_reg_optimized as faer_logistic_reg;

/// Fused logistic objective retaining one prediction/residual buffer across evaluations.
struct LogRegProblemFaer<'a> {
    problem: LogRegProblem<'a>,
    residual: Mat<f64>,
}

impl argmin::solver::quasinewton::FaerObjective for LogRegProblemFaer<'_> {
    fn evaluate(
        &mut self,
        w: MatRef<'_, f64>,
        mut gradient: faer::MatMut<'_, f64>,
    ) -> Result<f64, Error> {
        let p = &self.problem;
        let m = p.y.nrows() as f64;
        faer::linalg::matmul::matmul(
            self.residual.as_mut(),
            faer::Accum::Replace,
            p.x,
            w,
            1.0,
            faer::Par::Seq,
        );
        let loss =
            p.y.col(0)
                .iter()
                .zip(self.residual.col(0).iter())
                .map(|(y, z)| stable_log_loss(*y, *z))
                .sum::<f64>();
        faer::zip!(&mut self.residual, p.y).for_each(|faer::unzip!(z, y)| {
            *z = (stable_sigmoid(*z) - *y) * (1.0 / m);
        });
        faer::linalg::matmul::matmul(
            gradient.as_mut(),
            faer::Accum::Replace,
            p.x.transpose(),
            self.residual.as_ref(),
            1.0,
            faer::Par::Seq,
        );
        let mut cost = loss / m;
        if let Some(lambda) = p.l2_reg {
            let n_params = w.nrows() - p.add_bias as usize;
            cost += w
                .col(0)
                .iter()
                .take(n_params)
                .map(|x| x.powi(2))
                .sum::<f64>()
                * 0.5
                * lambda;
            for i in 0..n_params {
                gradient[(i, 0)] += lambda * w[(i, 0)];
            }
        }
        Ok(cost)
    }
}

/// Buffer-reusing logistic fit with the original initialization and penalty conventions.
pub fn faer_logistic_reg_optimized(
    x: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    add_bias: bool,
    l1_reg: Option<f64>,
    l2_reg: Option<f64>,
    tol: f64,
    max_iters: usize,
) -> Mat<f64> {
    use argmin::solver::quasinewton::{lbfgs_faer, LbfgsFaerOptions, LbfgsFaerWorkspace};
    let n = x.ncols();
    if n == 0 || x.nrows() == 0 || y.ncols() != 1 || y.nrows() != x.nrows() {
        return Mat::full(n, 1, f64::NAN);
    }
    let mut objective = LogRegProblemFaer {
        problem: LogRegProblem {
            x,
            y,
            add_bias,
            l2_reg,
        },
        residual: Mat::zeros(x.nrows(), 1),
    };
    let mut workspace = LbfgsFaerWorkspace::new(n, 10).unwrap();
    let mut rng = StdRng::seed_from_u64(42);
    let normal = Normal::new(0.0, 0.01).unwrap();
    let mut w = Mat::from_fn(n, 1, |_, _| rng.sample(normal));
    let options = LbfgsFaerOptions {
        max_iters,
        tolerance_grad: EPSILON.sqrt().max(tol),
        l1_coeff: l1_reg.map(|l1| l1.max(EPSILON)),
        ..Default::default()
    };
    match lbfgs_faer(&mut objective, w.as_mut(), options, &mut workspace) {
        Ok(_) => w,
        Err(_) => Mat::full(n, 1, f64::NAN),
    }
}

#[cfg(test)]
mod faer_objective_tests {
    use super::*;
    use argmin::solver::quasinewton::FaerObjective;

    #[test]
    fn fused_objective_matches_reference_and_finite_differences() {
        let x = faer::mat![[0.4, 1.0], [-0.8, 1.0], [1.2, 1.0], [0.0, 1.0]];
        let y = faer::mat![[1.0], [0.0], [0.0], [1.0]];
        for bias in [false, true] {
            for l2_reg in [None, Some(0.2)] {
                let reference = LogRegProblem {
                    x: x.as_ref(),
                    y: y.as_ref(),
                    add_bias: bias,
                    l2_reg,
                };
                let mut w = faer::mat![[0.7], [-0.2]];
                #[cfg(feature = "legacy")]
                let expected_cost = reference.cost(&w).unwrap();
                #[cfg(feature = "legacy")]
                let expected_gradient = reference.gradient(&w).unwrap();
                let mut objective = LogRegProblemFaer {
                    problem: reference,
                    residual: Mat::zeros(4, 1),
                };
                let mut gradient = Mat::zeros(2, 1);
                let actual = objective.evaluate(w.as_ref(), gradient.as_mut()).unwrap();
                assert!(actual.is_finite());
                #[cfg(feature = "legacy")]
                assert!((actual - expected_cost).abs() < 1e-14);
                let analytic_gradient = gradient.clone();
                for i in 0..2 {
                    let analytic = analytic_gradient[(i, 0)];
                    #[cfg(feature = "legacy")]
                    assert!((analytic - expected_gradient[(i, 0)]).abs() < 1e-14);
                    let initial = w[(i, 0)];
                    w[(i, 0)] = initial + 1e-5;
                    let plus = objective.evaluate(w.as_ref(), gradient.as_mut()).unwrap();
                    w[(i, 0)] = initial - 1e-5;
                    let minus = objective.evaluate(w.as_ref(), gradient.as_mut()).unwrap();
                    w[(i, 0)] = initial;
                    assert!((analytic - (plus - minus) / 2e-5).abs() < 1e-8);
                }
            }
        }
    }
}
