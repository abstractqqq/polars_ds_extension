// Serial, deterministic comparisons. See benches/README.md for methodology.
// The included source also contains unit-test imports under Cargo's bench cfg.
#[allow(unused_imports)]
#[path = "../../../src/linear/logistic/logistic_solver.rs"]
mod logistic_solver;
#[path = "../tests/support/mod.rs"]
mod support;
use argmin::legacy::core::{CostFunction, Error, Executor, Gradient};
use argmin::legacy::solver::{linesearch::MoreThuenteLineSearch, quasinewton::LBFGS};
use argmin::solver::quasinewton::*;
use faer::{Mat, MatMut, MatRef};
use rand::{rngs::StdRng, Rng, SeedableRng};
use rand_distr::Normal;
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

struct Diagonal;
impl CostFunction for Diagonal {
    type Param = Mat<f64>;
    type Output = f64;
    fn cost(&self, x: &Mat<f64>) -> Result<f64, Error> {
        Ok((0..x.nrows())
            .map(|i| {
                let center = (i as f64 * 0.7).sin();
                let scale = 0.1 + 9.9 * i as f64 / x.nrows() as f64;
                0.5 * scale * (x[(i, 0)] - center).powi(2)
            })
            .sum())
    }
}
impl Gradient for Diagonal {
    type Param = Mat<f64>;
    type Gradient = Mat<f64>;
    fn gradient(&self, x: &Mat<f64>) -> Result<Mat<f64>, Error> {
        Ok(Mat::from_fn(x.nrows(), 1, |i, _| {
            let scale = 0.1 + 9.9 * i as f64 / x.nrows() as f64;
            scale * (x[(i, 0)] - (i as f64 * 0.7).sin())
        }))
    }
}
impl FaerObjective for Diagonal {
    fn evaluate(
        &mut self,
        x: MatRef<'_, f64>,
        mut gradient: MatMut<'_, f64>,
    ) -> Result<f64, Error> {
        let mut cost = 0.0;
        for i in 0..x.nrows() {
            let scale = 0.1 + 9.9 * i as f64 / x.nrows() as f64;
            let diff = x[(i, 0)] - (i as f64 * 0.7).sin();
            gradient[(i, 0)] = scale * diff;
            cost += 0.5 * scale * diff * diff;
        }
        Ok(cost)
    }
}

fn reference_solver(initial: &Mat<f64>, l1: Option<f64>) -> Mat<f64> {
    let mut solver = LBFGS::new(MoreThuenteLineSearch::new(), 10);
    if let Some(l1) = l1 {
        solver = solver.with_l1_regularization(l1).unwrap();
    }
    Executor::new(Diagonal, solver)
        .configure(|s| s.param(initial.clone()).max_iters(500))
        .run()
        .unwrap()
        .state
        .best_param
        .unwrap()
}
fn optimized_solver(
    initial: &Mat<f64>,
    l1: Option<f64>,
    scratch: &mut LbfgsFaerWorkspace,
) -> Mat<f64> {
    let mut x = initial.clone();
    let result = lbfgs_faer(
        &mut Diagonal,
        x.as_mut(),
        LbfgsFaerOptions {
            max_iters: 500,
            l1_coeff: l1,
            ..Default::default()
        },
        scratch,
    )
    .unwrap();
    assert_eq!(result.termination, LbfgsFaerTermination::Converged);
    x
}

fn batch(run: &mut impl FnMut(bool) -> Mat<f64>, optimized: bool, repeats: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..repeats {
        black_box(run(optimized));
    }
    start.elapsed().as_secs_f64() * 1e9 / repeats as f64
}

fn compare(label: &str, quick: bool, mut run: impl FnMut(bool) -> Mat<f64>) {
    // Validate outside timing; NaNs must fail rather than disappear in a max reduction.
    let reference = run(false);
    let optimized = run(true);
    assert_eq!(reference.shape(), optimized.shape());
    let mut max_difference: f64 = 0.0;
    for (a, b) in reference
        .col_as_slice(0)
        .iter()
        .zip(optimized.col_as_slice(0))
    {
        assert!(
            a.is_finite() && b.is_finite(),
            "{label}: nonfinite coefficient"
        );
        max_difference = max_difference.max((a - b).abs());
    }
    assert!(
        max_difference < 1e-5,
        "{label}: coefficient difference {max_difference}"
    );
    let (_, normal_allocations) = support::allocations(|| black_box(run(false)));
    let (_, optimized_allocations) = support::allocations(|| black_box(run(true)));
    let target = if quick {
        Duration::from_millis(3)
    } else {
        Duration::from_millis(20)
    };
    let mut repeats = 1;
    while batch(&mut run, false, repeats) * (repeats as f64) < target.as_nanos() as f64
        && repeats < 1024
    {
        repeats *= 2;
    }
    let samples = if quick { 3 } else { 9 };
    let mut normal = Vec::with_capacity(samples);
    let mut optimized = Vec::with_capacity(samples);
    // Alternate order so that one implementation does not always run first.
    for sample in 0..samples {
        if sample % 2 == 0 {
            normal.push(batch(&mut run, false, repeats));
            optimized.push(batch(&mut run, true, repeats));
        } else {
            optimized.push(batch(&mut run, true, repeats));
            normal.push(batch(&mut run, false, repeats));
        }
    }
    normal.sort_by(f64::total_cmp);
    optimized.sort_by(f64::total_cmp);
    let speedup = normal[samples / 2] / optimized[samples / 2];
    for (path, timings, allocations, speedup) in [
        ("normal", normal, normal_allocations, 1.0),
        ("faer", optimized, optimized_allocations, speedup),
    ] {
        println!("{label},{path},{:.0},{:.0},{:.0},{allocations},{speedup:.3},{max_difference:.3e},{repeats},{samples}",
            timings[samples / 2], timings[0], timings[samples - 1]);
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.iter().any(|s| s == "--help" || s == "-h") {
        eprintln!("compare_paths [--quick] [--filter SUBSTRING]\nCSV output; serial Faer; timings include fit setup except explicitly named reused-workspace cases.");
        return;
    }
    let quick = args.iter().any(|s| s == "--quick");
    let filter = args
        .windows(2)
        .find(|pair| pair[0] == "--filter")
        .map(|pair| pair[1].as_str())
        .unwrap_or("");
    faer::set_global_parallelism(faer::Par::Seq);
    println!("suite,rows,parameters,penalty,path,median_ns,min_ns,max_ns,allocations,speedup,max_coefficient_difference,repeats,samples");
    for n in [16, 128, 512] {
        let initial = Mat::full(n, 1, 2.0);
        for l1 in [None, Some(0.05)] {
            let penalty = if l1.is_some() { "l1" } else { "none" };
            for reuse in [false, true] {
                let suite = if reuse {
                    "solver_reused_workspace"
                } else {
                    "solver_including_setup"
                };
                let label = format!("{suite},0,{n},{penalty}");
                if !label.contains(filter) {
                    continue;
                }
                let mut scratch = LbfgsFaerWorkspace::new(n, 10).unwrap();
                compare(&label, quick, |optimized| {
                    if !optimized {
                        return reference_solver(&initial, l1);
                    }
                    if reuse {
                        optimized_solver(&initial, l1, &mut scratch)
                    } else {
                        optimized_solver(&initial, l1, &mut LbfgsFaerWorkspace::new(n, 10).unwrap())
                    }
                });
            }
        }
    }
    for (rows, features) in [(256, 8), (4000, 32), (20000, 8), (1000, 128)] {
        let mut rng = StdRng::seed_from_u64(42);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let x = Mat::from_fn(rows, features + 1, |_, j| {
            if j == features {
                1.0
            } else {
                rng.sample(normal)
            }
        });
        let y = Mat::from_fn(rows, 1, |i, _| {
            let logit = 0.8 * x[(i, 0)] - 0.4 * x[(i, 1)] + 0.2;
            if rng.random::<f64>() < logistic_solver::stable_sigmoid(logit) {
                1.0
            } else {
                0.0
            }
        });
        for (penalty, l1, l2) in [
            ("none", None, None),
            ("l2", None, Some(0.01)),
            ("l1", Some(0.01), None),
            ("elastic_net", Some(0.01), Some(0.01)),
        ] {
            let label = format!("logistic_including_setup,{rows},{},{penalty}", features + 1);
            if !label.contains(filter) {
                continue;
            }
            compare(&label, quick, |optimized| {
                let fit = if optimized {
                    logistic_solver::faer_logistic_reg_optimized
                } else {
                    logistic_solver::faer_logistic_reg_legacy
                };
                fit(x.as_ref(), y.as_ref(), true, l1, l2, 1e-8, 200)
            });
        }
    }
}
