// Copyright 2018-2024 argmin developers
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://apache.org/licenses/LICENSE-2.0> or the MIT license <LICENSE-MIT or
// http://opensource.org/licenses/MIT>, at your option. This file may not be
// copied, modified, or distributed except according to those terms.

// Deactivating this lint here because it would make the Boolean expressions more difficult to
// read.
#![allow(clippy::nonminimal_bool)]

use crate::Error;
use faer::{linalg::matmul::dot::inner_prod, Conj, Mat};
#[cfg(feature = "serde1")]
use serde::{Deserialize, Serialize};

/// More–Thuente line search with the upstream safeguarded interpolation logic.
#[derive(Clone)]
#[cfg_attr(feature = "serde1", derive(Serialize, Deserialize))]
pub(crate) struct MoreThuenteState {
    pub(crate) finit: f64,
    pub(crate) dginit: f64,
    pub(crate) dgtest: f64,
    pub(crate) ftol: f64,
    pub(crate) gtol: f64,
    pub(crate) xtrapf: f64,
    pub(crate) width: f64,
    pub(crate) width1: f64,
    pub(crate) xtol: f64,
    pub(crate) alpha: f64,
    pub(crate) stpmin: f64,
    pub(crate) stpmax: f64,
    pub(crate) stp: Step,
    pub(crate) stx: Step,
    pub(crate) sty: Step,
    pub(crate) f: f64,
    pub(crate) brackt: bool,
    pub(crate) stage1: bool,
    pub(crate) infoc: usize,
}

#[derive(Clone, PartialEq, Debug)]
#[cfg_attr(feature = "serde1", derive(Serialize, Deserialize))]
pub(crate) struct Step {
    pub x: f64,
    pub fx: f64,
    pub gx: f64,
}

impl Step {
    pub fn new(x: f64, fx: f64, gx: f64) -> Self {
        Step { x, fx, gx }
    }
}

impl Default for Step {
    fn default() -> Self {
        Step {
            x: 0.0_f64,
            fx: 0.0_f64,
            gx: 0.0_f64,
        }
    }
}

impl MoreThuenteState {
    /// Construct a search with c1=1e-4 and c2=0.9.
    pub(crate) fn new() -> Self {
        MoreThuenteState {
            finit: f64::INFINITY,
            dginit: 0.0_f64,
            dgtest: 0.0_f64,
            ftol: 1e-4_f64,
            gtol: 0.9_f64,
            xtrapf: 4.0_f64,
            width: f64::NAN,
            width1: f64::NAN,
            xtol: 1e-10_f64,
            alpha: 1.0_f64,
            stpmin: f64::EPSILON.sqrt(),
            stpmax: f64::INFINITY,
            stp: Step::default(),
            stx: Step::default(),
            sty: Step::default(),
            f: f64::NAN,
            brackt: false,
            stage1: true,
            infoc: 1,
        }
    }
}
type CstepReturnValue = (Step, Step, Step, bool, f64, f64, usize);

fn cstep(
    stx: Step,
    sty: Step,
    stp: Step,
    brackt: bool,
    stpmin: f64,
    stpmax: f64,
) -> Result<CstepReturnValue, Error> {
    let mut info: usize = 0;
    let bound: bool;
    let mut stpf: f64;
    let stpc: f64;
    let stpq: f64;
    let mut brackt = brackt;

    // check inputs
    if (brackt && (stp.x <= stx.x.min(sty.x) || stp.x >= stx.x.max(sty.x)))
        || stx.gx * (stp.x - stx.x) >= 0.0_f64
        || stpmax < stpmin
    {
        return Ok((stx, sty, stp, brackt, stpmin, stpmax, info));
    }

    // determine if the derivatives have opposite sign
    let sgnd = stp.gx * (stx.gx / stx.gx.abs());

    if stp.fx > stx.fx {
        // First case. A higher function value. The minimum is bracketed. If the cubic step is closer to
        // stx.x than the quadratic step, the cubic step is taken, else the average of the cubic and
        // the quadratic steps is taken.
        info = 1;
        bound = true;
        let theta = 3.0_f64 * (stx.fx - stp.fx) / (stp.x - stx.x) + stx.gx + stp.gx;
        let tmp = [theta, stx.gx, stp.gx];
        // Check for a NaN or Inf in tmp before sorting
        if tmp.iter().any(|n| n.is_nan() || n.is_infinite()) {
            return Err(anyhow::anyhow!(
                "MoreThuenteLineSearch: NaN or Inf encountered during iteration"
            ));
        }
        let s = tmp.iter().max_by(|a, b| a.partial_cmp(b).unwrap()).unwrap();
        let mut gamma = *s * ((theta / *s).powi(2) - (stx.gx / *s) * (stp.gx / *s)).sqrt();
        if stp.x < stx.x {
            gamma = -gamma;
        }

        let p = (gamma - stx.gx) + theta;
        let q = ((gamma - stx.gx) + gamma) + stp.gx;
        let r = p / q;
        stpc = stx.x + r * (stp.x - stx.x);
        stpq = stx.x
            + ((stx.gx / ((stx.fx - stp.fx) / (stp.x - stx.x) + stx.gx)) / 2.0_f64)
                * (stp.x - stx.x);
        if (stpc - stx.x).abs() < (stpq - stx.x).abs() {
            stpf = stpc;
        } else {
            stpf = stpc + (stpq - stpc) / 2.0_f64;
        }
        brackt = true;
    } else if sgnd < 0.0_f64 {
        // Second case. A lower function value and derivatives of opposite sign. The minimum is
        // bracketed. If the cubic step is closer to stx.x than the quadratic (secant) step, the
        // cubic step is taken, else the quadratic step is taken.
        info = 2;
        bound = false;
        let theta = 3.0_f64 * (stx.fx - stp.fx) / (stp.x - stx.x) + stx.gx + stp.gx;
        let tmp = [theta, stx.gx, stp.gx];
        // Check for a NaN or Inf in tmp before sorting
        if tmp.iter().any(|n| n.is_nan() || n.is_infinite()) {
            return Err(anyhow::anyhow!(
                "MoreThuenteLineSearch: NaN or Inf encountered during iteration"
            ));
        }
        let s = tmp.iter().max_by(|a, b| a.partial_cmp(b).unwrap()).unwrap();
        let mut gamma = *s * ((theta / *s).powi(2) - (stx.gx / *s) * (stp.gx / *s)).sqrt();
        if stp.x > stx.x {
            gamma = -gamma;
        }
        let p = (gamma - stp.gx) + theta;
        let q = ((gamma - stp.gx) + gamma) + stx.gx;
        let r = p / q;
        stpc = stp.x + r * (stx.x - stp.x);
        stpq = stp.x + (stp.gx / (stp.gx - stx.gx)) * (stx.x - stp.x);
        if (stpc - stp.x).abs() > (stpq - stp.x).abs() {
            stpf = stpc;
        } else {
            stpf = stpq;
        }
        brackt = true;
    } else if stp.gx.abs() < stx.gx.abs() {
        // Third case. A lower function value, derivatives of the same sign, and the magnitude of
        // the derivative decreases. The cubic step is only used if the cubic tends to infinity in
        // the direction of the step or if the minimum of the cubic is beyond stp.x. Otherwise the
        // cubic step is defined to be either stpmin or stpmax. The quadratic (secant) step is
        // also computed and if the minimum is bracketed then the step closest to stx.x is taken,
        // else the step farthest away is taken.
        info = 3;
        bound = true;
        let theta = 3.0_f64 * (stx.fx - stp.fx) / (stp.x - stx.x) + stx.gx + stp.gx;
        let tmp = [theta, stx.gx, stp.gx];
        // Check for a NaN or Inf in tmp before sorting
        if tmp.iter().any(|n| n.is_nan() || n.is_infinite()) {
            return Err(anyhow::anyhow!(
                "`MoreThuenteLineSearch`: NaN or Inf encountered during iteration"
            ));
        }
        let s = tmp.iter().max_by(|a, b| a.partial_cmp(b).unwrap()).unwrap();
        // the case gamma == 0 only arises if the cubic does not tend to infinity in the direction
        // of the step.

        let mut gamma = *s
            * 0.0_f64
                .max((theta / *s).powi(2) - (stx.gx / *s) * (stp.gx / *s))
                .sqrt();
        if stp.x > stx.x {
            gamma = -gamma;
        }

        let p = (gamma - stp.gx) + theta;
        let q = (gamma + (stx.gx - stp.gx)) + gamma;
        let r = p / q;
        if r < 0.0_f64 && gamma != 0.0_f64 {
            stpc = stp.x + r * (stx.x - stp.x);
        } else if stp.x > stx.x {
            stpc = stpmax;
        } else {
            stpc = stpmin;
        }
        stpq = stp.x + (stp.gx / (stp.gx - stx.gx)) * (stx.x - stp.x);
        if brackt {
            if (stp.x - stpc).abs() < (stp.x - stpq).abs() {
                stpf = stpc;
            } else {
                stpf = stpq;
            }
        } else if (stp.x - stpc).abs() > (stp.x - stpq).abs() {
            stpf = stpc;
        } else {
            stpf = stpq;
        }
    } else {
        // Fourth case. A lower function value, derivatives of the same sign, and the magnitude of
        // the derivative does not decrease. If the minimum is not bracketed, the step is either
        // stpmin or stpmax, else the cubic step is taken.
        info = 4;
        bound = false;
        if brackt {
            let theta = 3.0_f64 * (stp.fx - sty.fx) / (sty.x - stp.x) + sty.gx + stp.gx;
            let tmp = [theta, sty.gx, stp.gx];
            // Check for a NaN or Inf in tmp before sorting
            if tmp.iter().any(|n| n.is_nan() || n.is_infinite()) {
                return Err(anyhow::anyhow!(
                    "MoreThuenteLineSearch: NaN or Inf encountered during iteration"
                ));
            }
            let s = tmp.iter().max_by(|a, b| a.partial_cmp(b).unwrap()).unwrap();
            let mut gamma = *s * ((theta / *s).powi(2) - (sty.gx / *s) * (stp.gx / *s)).sqrt();
            if stp.x > sty.x {
                gamma = -gamma;
            }
            let p = (gamma - stp.gx) + theta;
            let q = ((gamma - stp.gx) + gamma) + sty.gx;
            let r = p / q;
            stpc = stp.x + r * (sty.x - stp.x);
            stpf = stpc;
        } else if stp.x > stx.x {
            stpf = stpmax;
        } else {
            stpf = stpmin;
        }
    }
    // Update the interval of uncertainty. This update does not depend on the new step or the case
    // analysis above.

    let mut stx_o = stx;
    let mut sty_o = sty;
    let mut stp_o = stp;
    if stp_o.fx > stx_o.fx {
        sty_o = Step::new(stp_o.x, stp_o.fx, stp_o.gx);
    } else {
        if sgnd < 0.0_f64 {
            sty_o = Step::new(stx_o.x, stx_o.fx, stx_o.gx);
        }
        stx_o = Step::new(stp_o.x, stp_o.fx, stp_o.gx);
    }

    // compute the new step and safeguard it.

    stpf = stpmax.min(stpf);
    stpf = stpmin.max(stpf);

    stp_o.x = stpf;
    if brackt && bound {
        if sty_o.x > stx_o.x {
            stp_o.x = stp_o.x.min(stx_o.x + 0.66_f64 * (sty_o.x - stx_o.x));
        } else {
            stp_o.x = stp_o.x.max(stx_o.x + 0.66_f64 * (sty_o.x - stx_o.x));
        }
    }

    Ok((stx_o, sty_o, stp_o, brackt, stpmin, stpmax, info))
}

/// More–Thuente search using caller-owned trial and gradient buffers.
/// The objective returns its smooth cost and writes its smooth gradient together.
/// L1 projection and pseudo-gradients follow the reference OWL-QN implementation.
/// Returns `None` if the evaluation budget is exhausted. Buffers then hold the
/// last attempted point, which the caller must not treat as accepted.
#[allow(clippy::too_many_arguments)]
pub fn more_thuente_faer<O: crate::solver::quasinewton::FaerObjective>(
    objective: &mut O,
    param: faer::MatRef<'_, f64>,
    direction: faer::MatRef<'_, f64>,
    initial_gradient: faer::MatRef<'_, f64>,
    initial_cost: f64,
    l1_coeff: Option<f64>,
    orthant: faer::MatRef<'_, f64>,
    trial: &mut Mat<f64>,
    trial_gradient: &mut Mat<f64>,
    derivative_gradient: &mut Mat<f64>,
    max_evaluations: usize,
) -> Result<Option<f64>, Error> {
    let n = param.nrows();
    let column = |rows, cols| rows == n && cols == 1;
    if n == 0
        || param.ncols() != 1
        || !column(direction.nrows(), direction.ncols())
        || !column(initial_gradient.nrows(), initial_gradient.ncols())
        || !column(trial.nrows(), trial.ncols())
        || !column(trial_gradient.nrows(), trial_gradient.ncols())
        || !column(derivative_gradient.nrows(), derivative_gradient.ncols())
        || (l1_coeff.is_some() && !column(orthant.nrows(), orthant.ncols()))
        || !initial_cost.is_finite()
        || l1_coeff.is_some_and(|v| !v.is_finite() || v <= 0.0)
    {
        return Err(anyhow::anyhow!(
            "invalid More–Thuente dimensions or options"
        ));
    }
    let mut search = MoreThuenteState::new();
    search.finit = initial_cost;
    search.dginit = inner_prod(
        initial_gradient.col(0).transpose(),
        Conj::No,
        direction.col(0),
        Conj::No,
    );
    if !search.dginit.is_finite() || search.dginit >= 0.0 {
        return Err(anyhow::anyhow!(
            "More–Thuente requires a finite descent direction"
        ));
    }
    search.dgtest = search.ftol * search.dginit;
    search.width = search.stpmax - search.stpmin;
    search.width1 = 2.0 * search.width;
    search.stp = Step::new(search.alpha, f64::NAN, f64::NAN);
    search.stx = Step::new(0.0, initial_cost, search.dginit);
    search.sty = search.stx.clone();
    for _ in 0..max_evaluations {
        let (stmin, stmax) = search.prepare_step();
        faer::zip!(&mut *trial, param, direction).for_each(|faer::unzip!(out, x, d)| {
            *out = *x + search.stp.x * *d;
        });
        if l1_coeff.is_some() {
            faer::zip!(&mut *trial, orthant).for_each(|faer::unzip!(x, sign)| {
                let projected = (*x * *sign).signum();
                *x *= if projected > 0.0 { projected } else { 0.0 };
            });
        }
        search.f = objective.evaluate(trial.as_ref(), trial_gradient.as_mut())?;
        if !search.f.is_finite() || !trial_gradient.col_as_slice(0).iter().all(|g| g.is_finite()) {
            return Err(anyhow::anyhow!(
                "More–Thuente encountered a nonfinite objective or gradient"
            ));
        }
        if let Some(l1) = l1_coeff {
            search.f += l1 * trial.norm_l1();
        }
        let dg = if let Some(l1) = l1_coeff {
            crate::solver::quasinewton::faer_pseudo_gradient(
                trial.as_ref(),
                trial_gradient.as_ref(),
                derivative_gradient.as_mut(),
                l1,
            );
            inner_prod(
                direction.col(0).transpose(),
                Conj::No,
                derivative_gradient.col(0),
                Conj::No,
            )
        } else {
            inner_prod(
                direction.col(0).transpose(),
                Conj::No,
                trial_gradient.col(0),
                Conj::No,
            )
        };
        if !search.f.is_finite() || !dg.is_finite() {
            return Err(anyhow::anyhow!(
                "More–Thuente encountered a nonfinite cost or derivative"
            ));
        }
        if search.update_interval(dg, stmin, stmax)? {
            return Ok(Some(search.f));
        }
    }
    Ok(None)
}

impl MoreThuenteState {
    pub(crate) fn prepare_step(&mut self) -> (f64, f64) {
        // set the minimum and maximum steps to correspond to the present interval of uncertainty
        let (stmin, stmax) = if self.brackt {
            (self.stx.x.min(self.sty.x), self.stx.x.max(self.sty.x))
        } else {
            (
                self.stx.x,
                self.stp.x + self.xtrapf * (self.stp.x - self.stx.x),
            )
        };

        // alpha needs to be within bounds
        self.stp.x = self.stp.x.max(self.stpmin);
        self.stp.x = self.stp.x.min(self.stpmax);

        // If an unusual termination is to occur then let alpha be the lowest point obtained so
        // far.
        if (self.brackt && (self.stp.x <= stmin || self.stp.x >= stmax))
            || (self.brackt && (stmax - stmin) <= self.xtol * stmax)
            || self.infoc == 0
        {
            self.stp.x = self.stx.x;
        }

        (stmin, stmax)
    }

    pub(crate) fn update_interval(
        &mut self,
        dg: f64,
        stmin: f64,
        stmax: f64,
    ) -> Result<bool, Error> {
        let mut info = 0;
        let ftest1 = self.finit + self.stp.x * self.dgtest;
        // self.stp.fx = new_cost;
        // self.stp.gx = dg;

        if (self.brackt && (self.stp.x <= stmin || self.stp.x >= stmax)) || self.infoc == 0 {
            info = 6;
        }

        if (self.stp.x - self.stpmax).abs() < f64::EPSILON && self.f <= ftest1 && dg <= self.dgtest
        {
            info = 5;
        }

        if (self.stp.x - self.stpmin).abs() < f64::EPSILON && (self.f > ftest1 || dg >= self.dgtest)
        {
            info = 4;
        }

        if self.brackt && stmax - stmin <= self.xtol * stmax {
            info = 2;
        }

        if self.f <= ftest1 && dg.abs() <= self.gtol * (-self.dginit) {
            info = 1;
        }

        if info != 0 {
            return Ok(true);
        }

        if self.stage1 && self.f <= ftest1 && dg >= self.ftol.min(self.gtol) * self.dginit {
            self.stage1 = false;
        }

        if self.stage1 && self.f <= self.stp.fx && self.f > ftest1 {
            let fm = self.f - self.stp.x * self.dgtest;
            let fxm = self.stx.fx - self.stx.x * self.dgtest;
            let fym = self.sty.fx - self.sty.x * self.dgtest;
            let dgm = dg - self.dgtest;
            let dgxm = self.stx.gx - self.dgtest;
            let dgym = self.sty.gx - self.dgtest;

            let (stx1, sty1, stp1, brackt1, _stmin, _stmax, infoc) = cstep(
                Step::new(self.stx.x, fxm, dgxm),
                Step::new(self.sty.x, fym, dgym),
                Step::new(self.stp.x, fm, dgm),
                self.brackt,
                stmin,
                stmax,
            )?;

            self.stx.x = stx1.x;
            self.sty.x = sty1.x;
            self.stp.x = stp1.x;
            self.stx.fx = self.stx.fx + stx1.x * self.dgtest;
            self.sty.fx = self.sty.fx + sty1.x * self.dgtest;
            self.stx.gx = self.stx.gx + self.dgtest;
            self.sty.gx = self.sty.gx + self.dgtest;
            self.brackt = brackt1;
            self.stp = stp1;
            self.infoc = infoc;
        } else {
            let (stx1, sty1, stp1, brackt1, _stmin, _stmax, infoc) = cstep(
                self.stx.clone(),
                self.sty.clone(),
                Step::new(self.stp.x, self.f, dg),
                self.brackt,
                stmin,
                stmax,
            )?;
            self.stx = stx1;
            self.sty = sty1;
            self.stp = stp1;
            self.f = self.stp.fx;
            // dg = self.stp.gx;
            self.brackt = brackt1;
            self.infoc = infoc;
        }

        if self.brackt {
            if (self.sty.x - self.stx.x).abs() >= 0.66_f64 * self.width1 {
                self.stp.x = self.stx.x + 0.5_f64 * (self.sty.x - self.stx.x);
            }
            self.width1 = self.width;
            self.width = (self.sty.x - self.stx.x).abs();
        }
        Ok(false)
    }
}
