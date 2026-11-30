// Copyright 2018-2024 argmin developers
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://apache.org/licenses/LICENSE-2.0> or the MIT license <LICENSE-MIT or
// http://opensource.org/licenses/MIT>, at your option. This file may not be
// copied, modified, or distributed except according to those terms.

//! L-BFGS/OWL-QN with explicit workspaces and a fused objective interface.
use crate::{solver::linesearch::more_thuente_faer, Error};
use faer::{linalg::matmul::dot::inner_prod, Conj, Mat, MatMut, MatRef};

/// Evaluate a smooth objective and overwrite every entry of its gradient.
/// Implementations may retain prediction/residual scratch buffers across calls.
pub trait FaerObjective {
    fn evaluate(&mut self, param: MatRef<'_, f64>, gradient: MatMut<'_, f64>)
        -> Result<f64, Error>;
}

#[derive(Clone, Copy, Debug)]
pub struct LbfgsFaerOptions {
    pub max_iters: usize,
    pub tolerance_grad: f64,
    pub tolerance_cost: f64,
    pub l1_coeff: Option<f64>,
    pub max_line_search_evaluations: usize,
}
impl Default for LbfgsFaerOptions {
    fn default() -> Self {
        Self {
            max_iters: 200,
            tolerance_grad: f64::EPSILON.sqrt(),
            tolerance_cost: f64::EPSILON,
            l1_coeff: None,
            max_line_search_evaluations: 100,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LbfgsFaerTermination {
    Converged,
    MaxIters,
    LineSearchLimit,
    LineSearchFailed,
}

#[derive(Clone, Copy, Debug)]
pub struct LbfgsFaerResult {
    pub cost: f64,
    pub iterations: usize,
    pub termination: LbfgsFaerTermination,
}

/// Fixed-size scratch and circular history, reusable across fits of the same size.
/// Construct once; `lbfgs_faer` resets history without reallocating these buffers.
pub struct LbfgsFaerWorkspace {
    x: Mat<f64>,
    trial: Mat<f64>,
    best: Mat<f64>,
    raw_gradient: Mat<f64>,
    trial_gradient: Mat<f64>,
    gradient: Mat<f64>,
    derivative_gradient: Mat<f64>,
    direction: Mat<f64>,
    orthant: Mat<f64>,
    s: Vec<Mat<f64>>,
    y: Vec<Mat<f64>>,
    alpha: Vec<f64>,
    rho: Vec<f64>,
}
impl LbfgsFaerWorkspace {
    pub fn new(n: usize, history: usize) -> Result<Self, Error> {
        if n == 0 || history == 0 {
            return Err(anyhow::anyhow!(
                "parameter count and history must be positive"
            ));
        }
        let vector = || Mat::zeros(n, 1);
        Ok(Self {
            x: vector(),
            trial: vector(),
            best: vector(),
            raw_gradient: vector(),
            trial_gradient: vector(),
            gradient: vector(),
            derivative_gradient: vector(),
            direction: vector(),
            orthant: vector(),
            s: (0..history).map(|_| vector()).collect(),
            y: (0..history).map(|_| vector()).collect(),
            alpha: vec![0.0; history],
            rho: vec![0.0; history],
        })
    }
}

pub(crate) fn faer_pseudo_gradient(
    param: MatRef<'_, f64>,
    raw: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
    l1: f64,
) {
    faer::zip!(&mut out, param, raw).for_each(|faer::unzip!(out, p, g)| {
        let pos = *g + (*p + f64::MIN_POSITIVE).signum() * l1;
        let neg = *g + (*p - f64::MIN_POSITIVE).signum() * l1;
        *out = (if neg > 0.0 { neg } else { 0.0 }) + (if pos < 0.0 { pos } else { 0.0 });
    });
}

/// Optimize a column vector, writing the best accepted point back into `param`.
/// No executor, cloned solver, per-iteration history allocation, or scalar-vector
/// temporaries are needed. The objective controls any allocations it performs.
/// A failed/exhausted search returns the best point and an explicit termination;
/// an error on the initial objective evaluation is propagated.
pub fn lbfgs_faer<O: FaerObjective>(
    objective: &mut O,
    mut param: MatMut<'_, f64>,
    options: LbfgsFaerOptions,
    w: &mut LbfgsFaerWorkspace,
) -> Result<LbfgsFaerResult, Error> {
    if param.ncols() != 1
        || param.nrows() != w.x.nrows()
        || !options.tolerance_grad.is_finite()
        || options.tolerance_grad < 0.0
        || !options.tolerance_cost.is_finite()
        || options.tolerance_cost < 0.0
        || options.l1_coeff.is_some_and(|v| !v.is_finite() || v <= 0.0)
        || options.max_line_search_evaluations == 0
    {
        return Err(anyhow::anyhow!("invalid L-BFGS dimensions or options"));
    }
    w.x.copy_from(param.as_ref());
    let mut cost = objective.evaluate(w.x.as_ref(), w.raw_gradient.as_mut())?;
    if let Some(l1) = options.l1_coeff {
        cost += l1 * w.x.norm_l1();
    }
    if !cost.is_finite() || !w.raw_gradient.col_as_slice(0).iter().all(|g| g.is_finite()) {
        return Err(anyhow::anyhow!("nonfinite initial objective or gradient"));
    }
    w.best.copy_from(&w.x);
    let mut best_cost = cost;
    let mut previous_cost = f64::INFINITY;
    // Preserve the reference's initial termination test on the smooth gradient.
    w.gradient.copy_from(&w.raw_gradient);
    let capacity = w.s.len();
    let (mut len, mut next, mut iterations) = (0usize, 0usize, 0usize);
    let mut gamma = 1.0;
    let termination = loop {
        if w.gradient.norm_l2() < options.tolerance_grad
            || (previous_cost - cost).abs() < options.tolerance_cost
        {
            break LbfgsFaerTermination::Converged;
        }
        if iterations >= options.max_iters {
            break LbfgsFaerTermination::MaxIters;
        }
        if let Some(l1) = options.l1_coeff {
            faer_pseudo_gradient(
                w.x.as_ref(),
                w.raw_gradient.as_ref(),
                w.gradient.as_mut(),
                l1,
            );
        }
        if w.gradient.norm_l2() < options.tolerance_grad {
            break LbfgsFaerTermination::Converged;
        }
        w.direction.copy_from(&w.gradient);
        let oldest = (next + capacity - len) % capacity;
        for k in (0..len).rev() {
            let j = (oldest + k) % capacity;
            w.alpha[j] = inner_prod(
                w.s[j].col(0).transpose(),
                Conj::No,
                w.direction.col(0),
                Conj::No,
            ) * w.rho[j];
            faer::zip!(&mut w.direction, &w.y[j])
                .for_each(|faer::unzip!(q, y)| *q -= *y * w.alpha[j]);
        }
        for v in w.direction.col_as_slice_mut(0) {
            *v *= gamma;
        }
        for k in 0..len {
            let j = (oldest + k) % capacity;
            let beta = inner_prod(
                w.y[j].col(0).transpose(),
                Conj::No,
                w.direction.col(0),
                Conj::No,
            ) * w.rho[j];
            faer::zip!(&mut w.direction, &w.s[j])
                .for_each(|faer::unzip!(r, s)| *r += *s * (w.alpha[j] - beta));
        }
        if options.l1_coeff.is_some() {
            faer::zip!(&mut w.orthant, &mut w.direction, &w.x, &w.gradient).for_each(
                |faer::unzip!(xi, r, x, g)| {
                    let n = (*x - f64::MIN_POSITIVE).signum();
                    let p = (*x + f64::MIN_POSITIVE).signum();
                    let sign = (if n > 0.0 { n } else { 0.0 }) + (if p < 0.0 { p } else { 0.0 });
                    *xi = sign + (sign * sign - 1.0) * *g;
                    let sign = (*r * *g - f64::MIN_POSITIVE).signum();
                    *r = (if sign > 0.0 { sign } else { 0.0 }) * *r * -1.0;
                },
            );
        } else {
            for v in w.direction.col_as_slice_mut(0) {
                *v = -*v;
            }
        }
        let next_cost = match more_thuente_faer(
            objective,
            w.x.as_ref(),
            w.direction.as_ref(),
            w.gradient.as_ref(),
            cost,
            options.l1_coeff,
            w.orthant.as_ref(),
            &mut w.trial,
            &mut w.trial_gradient,
            &mut w.derivative_gradient,
            options.max_line_search_evaluations,
        ) {
            Ok(Some(c)) => c,
            Ok(None) => break LbfgsFaerTermination::LineSearchLimit,
            Err(_) => break LbfgsFaerTermination::LineSearchFailed,
        };
        faer::zip!(&mut w.s[next], &w.trial, &w.x)
            .for_each(|faer::unzip!(s, new, old)| *s = *new - *old);
        faer::zip!(&mut w.y[next], &w.trial_gradient, &w.raw_gradient)
            .for_each(|faer::unzip!(y, new, old)| *y = *new - *old);
        let sy = inner_prod(
            w.s[next].col(0).transpose(),
            Conj::No,
            w.y[next].col(0),
            Conj::No,
        );
        let yy = inner_prod(
            w.y[next].col(0).transpose(),
            Conj::No,
            w.y[next].col(0),
            Conj::No,
        );
        // Reset history on unusable curvature rather than poisoning subsequent steps.
        let inverse_curvature = 1.0 / sy;
        let scaling = sy / yy;
        if sy > 0.0
            && yy > 0.0
            && inverse_curvature.is_finite()
            && scaling.is_finite()
            && scaling > 0.0
        {
            w.rho[next] = inverse_curvature;
            gamma = scaling;
            next = (next + 1) % capacity;
            len = (len + 1).min(capacity);
        } else {
            // The overwritten slot may have held a live pair when the ring was full.
            len = 0;
            gamma = 1.0;
        }
        std::mem::swap(&mut w.x, &mut w.trial);
        std::mem::swap(&mut w.raw_gradient, &mut w.trial_gradient);
        if let Some(l1) = options.l1_coeff {
            faer_pseudo_gradient(
                w.x.as_ref(),
                w.raw_gradient.as_ref(),
                w.gradient.as_mut(),
                l1,
            );
        } else {
            w.gradient.copy_from(&w.raw_gradient);
        }
        previous_cost = cost;
        cost = next_cost;
        iterations += 1;
        if cost < best_cost {
            best_cost = cost;
            w.best.copy_from(&w.x);
        }
    };
    param.copy_from(&w.best);
    Ok(LbfgsFaerResult {
        cost: best_cost,
        iterations,
        termination,
    })
}
