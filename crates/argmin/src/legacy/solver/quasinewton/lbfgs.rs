// Copyright 2018-2024 argmin developers
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://apache.org/licenses/LICENSE-2.0> or the MIT license <LICENSE-MIT or
// http://opensource.org/licenses/MIT>, at your option. This file may not be
// copied, modified, or distributed except according to those terms.

use crate::legacy::core::{
    CostFunction, Error, Executor, Gradient, IterState, LineSearch, OptimizationResult, Problem,
    Solver, State, TerminationReason, TerminationStatus, KV,
};
use faer::{linalg::matmul::dot::inner_prod, Conj, Mat, Scale};
#[cfg(feature = "serde1")]
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

fn calculate_pseudo_gradient(l1_coeff: f64, param: &Mat<f64>, gradient: &Mat<f64>) -> Mat<f64> {
    faer::zip!(param, gradient).map(|faer::unzip!(p, g)| {
        // Preserve the original signed-zero and subnormal behavior at the L1 kink.
        let positive = *g + (*p + f64::MIN_POSITIVE).signum() * l1_coeff;
        let negative = *g + (*p - f64::MIN_POSITIVE).signum() * l1_coeff;
        (if negative > 0.0 { negative } else { 0.0 })
            + (if positive < 0.0 { positive } else { 0.0 })
    })
}

/// L-BFGS with optional OWL-QN L1 regularization for column matrices of f64.
#[derive(Clone)]
#[cfg_attr(feature = "serde1", derive(Serialize, Deserialize))]
pub struct LBFGS<L> {
    linesearch: L,
    m: usize,
    s: VecDeque<Mat<f64>>,
    y: VecDeque<Mat<f64>>,
    tol_grad: f64,
    tol_cost: f64,
    l1_coeff: Option<f64>,
    l1_prev_unreg_grad: Option<Mat<f64>>,
}

impl<L> LBFGS<L> {
    /// Construct a solver with a line search and history size `m`.
    pub fn new(linesearch: L, m: usize) -> Self {
        LBFGS {
            linesearch,
            m,
            s: VecDeque::with_capacity(m),
            y: VecDeque::with_capacity(m),
            tol_grad: f64::EPSILON.sqrt(),
            tol_cost: f64::EPSILON,
            l1_coeff: None,
            l1_prev_unreg_grad: None,
        }
    }

    /// Stop when the gradient norm is below this nonnegative tolerance.
    pub fn with_tolerance_grad(mut self, tol_grad: f64) -> Result<Self, Error> {
        if tol_grad < 0.0_f64 {
            return Err(argmin_error!(
                InvalidParameter,
                "`L-BFGS`: gradient tolerance must be >= 0."
            ));
        }
        self.tol_grad = tol_grad;
        Ok(self)
    }

    /// Stop when the absolute cost change is below this nonnegative tolerance.
    pub fn with_tolerance_cost(mut self, tol_cost: f64) -> Result<Self, Error> {
        if tol_cost < 0.0_f64 {
            return Err(argmin_error!(
                InvalidParameter,
                "`L-BFGS`: cost tolerance must be >= 0."
            ));
        }
        self.tol_cost = tol_cost;
        Ok(self)
    }

    /// Enable OWL-QN with a strictly positive L1 coefficient.
    pub fn with_l1_regularization(mut self, l1_coeff: f64) -> Result<Self, Error> {
        if l1_coeff <= 0.0_f64 {
            return Err(argmin_error!(
                InvalidParameter,
                "`L-BFGS`: coefficient of L1-regularization must be > 0."
            ));
        }
        self.l1_coeff = Some(l1_coeff);
        Ok(self)
    }
}

struct LineSearchProblem<O> {
    problem: O,
    xi: Option<Mat<f64>>,
    l1_coeff: Option<f64>,
}

impl<O> LineSearchProblem<O> {
    fn new(problem: O) -> Self {
        Self {
            problem,
            xi: None,
            l1_coeff: None,
        }
    }

    fn with_l1_constraint(&mut self, l1_coeff: f64, param: &Mat<f64>, pseudo_gradient: &Mat<f64>) {
        self.xi = Some(
            faer::zip!(param, pseudo_gradient).map(|faer::unzip!(p, g)| {
                let n = (*p - f64::MIN_POSITIVE).signum();
                let p = (*p + f64::MIN_POSITIVE).signum();
                let sign = (if n > 0.0 { n } else { 0.0 }) + (if p < 0.0 { p } else { 0.0 });
                sign + (sign * sign - 1.0) * *g
            }),
        );
        self.l1_coeff = Some(l1_coeff);
    }
}

impl<O> CostFunction for LineSearchProblem<O>
where
    O: CostFunction<Param = Mat<f64>, Output = f64>,
{
    type Param = Mat<f64>;
    type Output = f64;

    fn cost(&self, param: &Self::Param) -> Result<Self::Output, Error> {
        if let Some(xi) = self.xi.as_ref() {
            let param = project(param, xi);
            let cost = self.problem.cost(&param)?;
            Ok(cost + self.l1_coeff.unwrap() * param.norm_l1())
        } else {
            self.problem.cost(param)
        }
    }
}

impl<O> Gradient for LineSearchProblem<O>
where
    O: Gradient<Param = Mat<f64>, Gradient = Mat<f64>>,
{
    type Param = Mat<f64>;
    type Gradient = Mat<f64>;

    fn gradient(&self, param: &Self::Param) -> Result<Self::Gradient, Error> {
        if let Some(xi) = self.xi.as_ref() {
            let param = project(param, xi);
            let gradient = self.problem.gradient(&param)?;
            Ok(calculate_pseudo_gradient(
                self.l1_coeff.unwrap(),
                &param,
                &gradient,
            ))
        } else {
            self.problem.gradient(param)
        }
    }
}

impl<O, L> Solver<O, IterState<Mat<f64>, Mat<f64>, (), (), (), f64>> for LBFGS<L>
where
    O: CostFunction<Param = Mat<f64>, Output = f64>
        + Gradient<Param = Mat<f64>, Gradient = Mat<f64>>,
    L: Clone
        + LineSearch<Mat<f64>, f64>
        + Solver<LineSearchProblem<O>, IterState<Mat<f64>, Mat<f64>, (), (), (), f64>>,
{
    fn name(&self) -> &str {
        "L-BFGS"
    }

    fn init(
        &mut self,
        problem: &mut Problem<O>,
        mut state: IterState<Mat<f64>, Mat<f64>, (), (), (), f64>,
    ) -> Result<(IterState<Mat<f64>, Mat<f64>, (), (), (), f64>, Option<KV>), Error> {
        let param = state.take_param().ok_or_else(argmin_error_closure!(
            NotInitialized,
            concat!(
                "`L-BFGS` requires an initial parameter vector. ",
                "Please provide an initial guess via `Executor`s `configure` method."
            )
        ))?;

        let cost = state.get_cost();
        let cost = if cost.is_infinite() {
            if let Some(l1_coeff) = self.l1_coeff {
                problem.cost(&param)? + l1_coeff * param.norm_l1()
            } else {
                problem.cost(&param)?
            }
        } else {
            cost
        };

        let grad = state
            .take_gradient()
            .map(Result::Ok)
            .unwrap_or_else(|| problem.gradient(&param))?;

        Ok((state.param(param).cost(cost).gradient(grad), None))
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<O>,
        mut state: IterState<Mat<f64>, Mat<f64>, (), (), (), f64>,
    ) -> Result<(IterState<Mat<f64>, Mat<f64>, (), (), (), f64>, Option<KV>), Error> {
        let param = state.take_param().ok_or_else(argmin_error_closure!(
            PotentialBug,
            "`L-BFGS`: Parameter vector in state not set."
        ))?;
        let cur_cost = state.get_cost();

        // If L1 regularization is enabled, the state contains pseudo gradient.
        let mut prev_grad = state.take_gradient().ok_or_else(argmin_error_closure!(
            PotentialBug,
            "`L-BFGS`: Gradient in state not set."
        ))?;
        if let Some(l1_coeff) = self.l1_coeff {
            if self.l1_prev_unreg_grad.is_none() {
                self.l1_prev_unreg_grad = Some(prev_grad.clone());
                prev_grad = calculate_pseudo_gradient(l1_coeff, &param, &prev_grad)
            }
        }

        let gamma: f64 = if let (Some(sk), Some(yk)) = (self.s.back(), self.y.back()) {
            inner_prod(sk.col(0).transpose(), Conj::No, yk.col(0), Conj::No)
                / inner_prod(yk.col(0).transpose(), Conj::No, yk.col(0), Conj::No)
        } else {
            1.0_f64
        };

        // L-BFGS two-loop recursion
        #[allow(clippy::redundant_clone)]
        let mut q = prev_grad.clone();
        let cur_m = self.s.len();
        let mut alpha: Vec<f64> = vec![0.0_f64; cur_m];
        let mut rho: Vec<f64> = vec![0.0_f64; cur_m];
        for (i, (sk, yk)) in self.s.iter().rev().zip(self.y.iter().rev()).enumerate() {
            let yksk: f64 = inner_prod(yk.col(0).transpose(), Conj::No, sk.col(0), Conj::No);
            let rho_t = 1.0_f64 / yksk;
            let skq: f64 = inner_prod(sk.col(0).transpose(), Conj::No, q.col(0), Conj::No);
            let alpha_t = skq * rho_t;
            faer::zip!(&mut q, yk).for_each(|faer::unzip!(q, y)| *q -= *y * alpha_t);
            rho[cur_m - i - 1] = rho_t;
            alpha[cur_m - i - 1] = alpha_t;
        }
        let mut r = Scale(gamma) * &q;
        for (i, (sk, yk)) in self.s.iter().zip(self.y.iter()).enumerate() {
            let beta: f64 = inner_prod(yk.col(0).transpose(), Conj::No, r.col(0), Conj::No);
            let beta = beta * rho[i];
            faer::zip!(&mut r, sk).for_each(|faer::unzip!(r, s)| *r += *s * (alpha[i] - beta));
        }

        let mut line_problem = LineSearchProblem::new(problem.take_problem().unwrap());
        let d = if let Some(l1_coeff) = self.l1_coeff {
            line_problem.with_l1_constraint(l1_coeff, &param, &prev_grad);
            faer::zip!(&r, &prev_grad).map(|faer::unzip!(r, g)| {
                let sign = (*r * *g - f64::MIN_POSITIVE).signum();
                (if sign > 0.0 { sign } else { 0.0 }) * *r * -1.0
            })
        } else {
            Scale(-1.0) * &r
        };

        self.linesearch.search_direction(d);

        // Run line search
        let linesearch_result = Executor::new(line_problem, self.linesearch.clone())
            .configure(|config| {
                config
                    .param(param.clone())
                    .gradient(prev_grad.clone())
                    .cost(cur_cost)
            })
            .ctrlc(false)
            .run();

        let OptimizationResult {
            problem: mut line_problem,
            state: mut linesearch_state,
            ..
        } = match linesearch_result {
            Ok(res) => res,
            Err(e) => {
                return Ok((
                    state.terminate_with(TerminationReason::SolverExit(format!(
                        "Line search terminated with: '{e}'",
                    ))),
                    Some(kv!("gamma" => gamma;)),
                ))
            }
        };

        let mut xk1 = linesearch_state.take_param().unwrap();
        let next_cost = linesearch_state.get_cost();

        // take back problem and take care of function evaluation counts
        let mut internal_line_problem = line_problem.take_problem().unwrap();
        let xi = internal_line_problem.xi.take();
        problem.problem = Some(internal_line_problem.problem);
        problem.consume_func_counts(line_problem);
        if let Some(xi) = xi {
            xk1 = project(&xk1, &xi);
        }

        if state.get_iter() >= self.m as u64 {
            self.s.pop_front();
            self.y.pop_front();
        }

        let grad = problem.gradient(&xk1)?;

        self.s.push_back(&xk1 - &param);
        let grad = if let Some(l1_coeff) = self.l1_coeff {
            // Stores unregularized gradient and returns L1 gradient.
            let pseudo_grad = calculate_pseudo_gradient(l1_coeff, &xk1, &grad);
            self.y
                .push_back(&grad - self.l1_prev_unreg_grad.as_ref().unwrap());
            self.l1_prev_unreg_grad = Some(grad);
            pseudo_grad
        } else {
            self.y.push_back(&grad - &prev_grad);
            grad
        };

        Ok((
            state.param(xk1).cost(next_cost).gradient(grad),
            Some(kv!("gamma" => gamma;)),
        ))
    }

    fn terminate(
        &mut self,
        state: &IterState<Mat<f64>, Mat<f64>, (), (), (), f64>,
    ) -> TerminationStatus {
        if state.get_gradient().unwrap().norm_l2() < self.tol_grad {
            return TerminationStatus::Terminated(TerminationReason::SolverConverged);
        }
        if (state.get_prev_cost() - state.get_cost()).abs() < self.tol_cost {
            return TerminationStatus::Terminated(TerminationReason::SolverConverged);
        }
        TerminationStatus::NotTerminated
    }
}

// Project a trial point onto the OWL-QN orthant before evaluating it.
fn project(param: &Mat<f64>, xi: &Mat<f64>) -> Mat<f64> {
    faer::zip!(param, xi).map(|faer::unzip!(p, x)| {
        let sign = (*p * *x).signum();
        (if sign > 0.0 { sign } else { 0.0 }) * *p
    })
}
