// Copyright 2018-2024 argmin developers
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://apache.org/licenses/LICENSE-2.0> or the MIT license <LICENSE-MIT or
// http://opensource.org/licenses/MIT>, at your option. This file may not be
// copied, modified, or distributed except according to those terms.

// Deactivating this lint here because it would make the Boolean expressions more difficult to
// read.
#![allow(clippy::nonminimal_bool)]

use crate::legacy::core::{
    CostFunction, Error, Gradient, IterState, LineSearch, Problem, Solver, State,
    TerminationReason, KV,
};
use faer::{linalg::matmul::dot::inner_prod, Conj, Mat, Scale};
#[cfg(feature = "serde1")]
use serde::{Deserialize, Serialize};

use crate::solver::linesearch::{MoreThuenteState, Step};
/// Reference More–Thuente solver using the legacy executor and state API.
#[derive(Clone)]
#[cfg_attr(feature = "serde1", derive(Serialize, Deserialize))]
pub struct MoreThuenteLineSearch {
    state: MoreThuenteState,
    search_direction: Option<Mat<f64>>,
    init_param: Option<Mat<f64>>,
    init_grad: Option<Mat<f64>>,
}
impl MoreThuenteLineSearch {
    pub fn new() -> Self {
        Self {
            state: MoreThuenteState::new(),
            search_direction: None,
            init_param: None,
            init_grad: None,
        }
    }
    /// Set sufficient-decrease and curvature constants (0 < c1 < c2 < 1).
    pub fn with_c(mut self, c1: f64, c2: f64) -> Result<Self, Error> {
        if c1 <= 0.0_f64 || c1 >= c2 {
            return Err(argmin_error!(
                InvalidParameter,
                "`MoreThuenteLineSearch`: Parameter c1 must be in (0, c2)."
            ));
        }
        if c2 <= c1 || c2 >= 1.0_f64 {
            return Err(argmin_error!(
                InvalidParameter,
                "`MoreThuenteLineSearch`: Parameter c2 must be in (c1, 1)."
            ));
        }
        self.state.ftol = c1;
        self.state.gtol = c2;
        Ok(self)
    }

    /// Set nonnegative lower and upper bounds on the step.
    pub fn with_bounds(mut self, step_min: f64, step_max: f64) -> Result<Self, Error> {
        if step_min < 0.0_f64 {
            return Err(argmin_error!(
                InvalidParameter,
                "`MoreThuenteLineSearch`: step_min must be >= 0.0."
            ));
        }
        if step_max <= step_min {
            return Err(argmin_error!(
                InvalidParameter,
                "`MoreThuenteLineSearch`: step_min must be smaller than step_max."
            ));
        }
        self.state.stpmin = step_min;
        self.state.stpmax = step_max;
        Ok(self)
    }

    /// Set the nonnegative relative interval-width stopping tolerance.
    pub fn with_width_tolerance(mut self, xtol: f64) -> Result<Self, Error> {
        if xtol < 0.0_f64 {
            return Err(argmin_error!(
                InvalidParameter,
                "`MoreThuenteLineSearch`: relative width tolerance must be >= 0.0."
            ));
        }
        self.state.xtol = xtol;
        Ok(self)
    }
}

impl Default for MoreThuenteLineSearch {
    fn default() -> Self {
        MoreThuenteLineSearch::new()
    }
}

impl LineSearch<Mat<f64>, f64> for MoreThuenteLineSearch {
    fn search_direction(&mut self, search_direction: Mat<f64>) {
        self.search_direction = Some(search_direction);
    }

    fn initial_step_length(&mut self, alpha: f64) -> Result<(), Error> {
        if alpha <= 0.0_f64 {
            return Err(argmin_error!(
                InvalidParameter,
                "MoreThuenteLineSearch: Initial alpha must be > 0."
            ));
        }
        self.state.alpha = alpha;
        Ok(())
    }
}

impl<O> Solver<O, IterState<Mat<f64>, Mat<f64>, (), (), (), f64>> for MoreThuenteLineSearch
where
    O: CostFunction<Param = Mat<f64>, Output = f64>
        + Gradient<Param = Mat<f64>, Gradient = Mat<f64>>,
{
    fn name(&self) -> &str {
        "More-Thuente Line search"
    }

    fn init(
        &mut self,
        problem: &mut Problem<O>,
        mut state: IterState<Mat<f64>, Mat<f64>, (), (), (), f64>,
    ) -> Result<(IterState<Mat<f64>, Mat<f64>, (), (), (), f64>, Option<KV>), Error> {
        check_param!(
            self.search_direction,
            concat!(
                "`MoreThuenteLineSearch`: Search direction not initialized. ",
                "Call `search_direction` before executing the solver."
            )
        );

        self.init_param = Some(state.take_param().ok_or_else(argmin_error_closure!(
            NotInitialized,
            concat!(
                "`MoreThuenteLineSearch` requires an initial parameter vector. ",
                "Please provide an initial guess via `Executor`s `configure` method."
            )
        ))?);

        let cost = state.get_cost();
        self.state.finit = if cost.is_infinite() {
            problem.cost(self.init_param.as_ref().unwrap())?
        } else {
            cost
        };

        self.init_grad = Some(
            state
                .take_gradient()
                .map(Result::Ok)
                .unwrap_or_else(|| problem.gradient(self.init_param.as_ref().unwrap()))?,
        );

        self.state.dginit = inner_prod(
            self.init_grad.as_ref().unwrap().col(0).transpose(),
            Conj::No,
            self.search_direction.as_ref().unwrap().col(0),
            Conj::No,
        );

        // compute search direction in 1D
        if self.state.dginit >= 0.0_f64 {
            return Err(argmin_error!(
                ConditionViolated,
                "`MoreThuenteLineSearch`: Search direction must be a descent direction."
            ));
        }

        self.state.stage1 = true;
        self.state.brackt = false;

        self.state.dgtest = self.state.ftol * self.state.dginit;
        self.state.width = self.state.stpmax - self.state.stpmin;
        self.state.width1 = 2.0_f64 * self.state.width;
        self.state.f = self.state.finit;

        self.state.stp = Step::new(self.state.alpha, f64::NAN, f64::NAN);
        self.state.stx = Step::new(0.0_f64, self.state.finit, self.state.dginit);
        self.state.sty = Step::new(0.0_f64, self.state.finit, self.state.dginit);

        Ok((state, None))
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<O>,
        state: IterState<Mat<f64>, Mat<f64>, (), (), (), f64>,
    ) -> Result<(IterState<Mat<f64>, Mat<f64>, (), (), (), f64>, Option<KV>), Error> {
        let (stmin, stmax) = self.state.prepare_step();

        // Evaluate the function and gradient at new stp.x and compute the directional derivative
        let new_param = self.init_param.as_ref().unwrap()
            + Scale(self.state.stp.x) * self.search_direction.as_ref().unwrap();
        self.state.f = problem.cost(&new_param)?;
        let new_grad = problem.gradient(&new_param)?;
        let cur_cost = self.state.f;
        let cur_param = new_param;
        let cur_grad = new_grad.clone();
        // self.state.stx.fx = new_cost;
        let dg = inner_prod(
            self.search_direction.as_ref().unwrap().col(0).transpose(),
            Conj::No,
            new_grad.col(0),
            Conj::No,
        );
        if self.state.update_interval(dg, stmin, stmax)? {
            return Ok((
                state
                    .param(cur_param)
                    .cost(cur_cost)
                    .gradient(cur_grad)
                    .terminate_with(TerminationReason::SolverConverged),
                None,
            ));
        }

        Ok((state, None))
    }
}
