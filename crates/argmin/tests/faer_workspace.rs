mod support;
use argmin::solver::quasinewton::*;
use argmin::Error;
use faer::{Mat, MatMut, MatRef};

struct Diagonal {
    evaluations: usize,
}
impl FaerObjective for Diagonal {
    fn evaluate(&mut self, x: MatRef<'_, f64>, mut g: MatMut<'_, f64>) -> Result<f64, Error> {
        self.evaluations += 1;
        let mut cost = 0.0;
        for i in 0..x.nrows() {
            let center = if i % 2 == 0 { 1.0 } else { -0.01 };
            let scale = (i + 1) as f64;
            let diff = x[(i, 0)] - center;
            g[(i, 0)] = scale * diff;
            cost += 0.5 * scale * diff * diff;
        }
        Ok(cost)
    }
}

#[test]
fn history_wraps_and_workspace_reuses_without_allocating() {
    let mut workspace = LbfgsFaerWorkspace::new(12, 3).unwrap();
    let mut x = Mat::full(12, 1, 4.0);
    for l1 in [None, Some(0.5), None] {
        x.fill(4.0);
        let mut objective = Diagonal { evaluations: 0 };
        let options = LbfgsFaerOptions {
            l1_coeff: l1,
            max_iters: 500,
            ..Default::default()
        };
        let (result, allocations) = support::allocations(|| {
            lbfgs_faer(&mut objective, x.as_mut(), options, &mut workspace)
        });
        let result = result.unwrap();
        assert_eq!(
            allocations, 0,
            "solver allocations after workspace initialization"
        );
        assert_eq!(result.termination, LbfgsFaerTermination::Converged);
        assert!(result.iterations > 3, "exercise the circular history");
        assert!(objective.evaluations > result.iterations);
        for i in 0..12 {
            let center: f64 = if i % 2 == 0 { 1.0 } else { -0.01 };
            let expected =
                center.signum() * (center.abs() - l1.unwrap_or(0.0) / (i + 1) as f64).max(0.0);
            assert!((x[(i, 0)] - expected).abs() < 1e-7);
        }
    }
}

#[test]
fn search_budget_preserves_best_and_workspace_can_be_reused() {
    let mut workspace = LbfgsFaerWorkspace::new(12, 3).unwrap();
    let mut x = Mat::full(12, 1, 4.0);
    let mut objective = Diagonal { evaluations: 0 };
    let result = lbfgs_faer(
        &mut objective,
        x.as_mut(),
        LbfgsFaerOptions {
            max_line_search_evaluations: 1,
            ..Default::default()
        },
        &mut workspace,
    )
    .unwrap();
    assert_eq!(result.termination, LbfgsFaerTermination::LineSearchLimit);
    assert!(x.col_as_slice(0).iter().all(|v| *v == 4.0));
    let result = lbfgs_faer(
        &mut objective,
        x.as_mut(),
        Default::default(),
        &mut workspace,
    )
    .unwrap();
    assert_eq!(result.termination, LbfgsFaerTermination::Converged);
}

#[test]
fn validates_options_and_initial_objective() {
    let mut workspace = LbfgsFaerWorkspace::new(12, 3).unwrap();
    let mut x = Mat::full(12, 1, 4.0);
    let mut objective = Diagonal { evaluations: 0 };
    assert!(LbfgsFaerWorkspace::new(12, 0).is_err());
    assert!(lbfgs_faer(
        &mut objective,
        x.as_mut(),
        LbfgsFaerOptions {
            l1_coeff: Some(f64::NAN),
            ..Default::default()
        },
        &mut workspace
    )
    .is_err());
    assert_eq!(objective.evaluations, 0);
    x[(0, 0)] = f64::NAN;
    assert!(lbfgs_faer(
        &mut objective,
        x.as_mut(),
        Default::default(),
        &mut workspace
    )
    .is_err());
}

#[test]
fn rosenbrock_converges_with_a_small_history() {
    struct Rosenbrock;
    impl FaerObjective for Rosenbrock {
        fn evaluate(&mut self, x: MatRef<'_, f64>, mut g: MatMut<'_, f64>) -> Result<f64, Error> {
            let a = 1.0 - x[(0, 0)];
            let b = x[(1, 0)] - x[(0, 0)].powi(2);
            g[(0, 0)] = -2.0 * a - 400.0 * x[(0, 0)] * b;
            g[(1, 0)] = 200.0 * b;
            Ok(a * a + 100.0 * b * b)
        }
    }
    let mut x = faer::mat![[-1.2], [1.0]];
    let mut workspace = LbfgsFaerWorkspace::new(2, 3).unwrap();
    let result = lbfgs_faer(
        &mut Rosenbrock,
        x.as_mut(),
        LbfgsFaerOptions {
            max_iters: 500,
            ..Default::default()
        },
        &mut workspace,
    )
    .unwrap();
    assert_eq!(result.termination, LbfgsFaerTermination::Converged);
    assert!(result.cost < 1e-14);
    assert!((x[(0, 0)] - 1.0).abs() < 1e-6 && (x[(1, 0)] - 1.0).abs() < 1e-6);
}

#[test]
fn nonfinite_trial_returns_best_with_explicit_failure() {
    struct Broken {
        evaluations: usize,
    }
    impl FaerObjective for Broken {
        fn evaluate(&mut self, _: MatRef<'_, f64>, mut g: MatMut<'_, f64>) -> Result<f64, Error> {
            g.fill(1.0);
            self.evaluations += 1;
            Ok(if self.evaluations == 1 { 1.0 } else { f64::NAN })
        }
    }
    let mut x = Mat::full(2, 1, 4.0);
    let mut workspace = LbfgsFaerWorkspace::new(2, 3).unwrap();
    let result = lbfgs_faer(
        &mut Broken { evaluations: 0 },
        x.as_mut(),
        Default::default(),
        &mut workspace,
    )
    .unwrap();
    assert_eq!(result.termination, LbfgsFaerTermination::LineSearchFailed);
    assert_eq!(result.cost, 1.0);
    assert_eq!(x.col_as_slice(0), &[4.0, 4.0]);
}

#[test]
fn l1_search_rejects_a_nonfinite_smooth_gradient() {
    struct BrokenGradient {
        evaluations: usize,
    }
    impl FaerObjective for BrokenGradient {
        fn evaluate(&mut self, _: MatRef<'_, f64>, mut g: MatMut<'_, f64>) -> Result<f64, Error> {
            self.evaluations += 1;
            g.fill(if self.evaluations == 1 { 1.0 } else { f64::NAN });
            Ok(if self.evaluations == 1 { 1.0 } else { 0.0 })
        }
    }
    let mut x = Mat::full(2, 1, 4.0);
    let mut workspace = LbfgsFaerWorkspace::new(2, 3).unwrap();
    let result = lbfgs_faer(
        &mut BrokenGradient { evaluations: 0 },
        x.as_mut(),
        LbfgsFaerOptions {
            l1_coeff: Some(0.1),
            ..Default::default()
        },
        &mut workspace,
    )
    .unwrap();
    assert_eq!(result.termination, LbfgsFaerTermination::LineSearchFailed);
    assert_eq!(x.col_as_slice(0), &[4.0, 4.0]);
}
