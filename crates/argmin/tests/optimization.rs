use argmin::legacy::core::{CostFunction, Error, Executor, Gradient, LineSearch};
use argmin::legacy::solver::{linesearch::MoreThuenteLineSearch, quasinewton::LBFGS};
use faer::Mat;

struct Quadratic;
const CENTER: [f64; 4] = [3.0, -2.0, 0.2, -0.1];

impl CostFunction for Quadratic {
    type Param = Mat<f64>;
    type Output = f64;
    fn cost(&self, x: &Mat<f64>) -> Result<f64, Error> {
        Ok(CENTER
            .iter()
            .enumerate()
            .map(|(i, c)| 0.5 * (x[(i, 0)] - c).powi(2))
            .sum())
    }
}

impl Gradient for Quadratic {
    type Param = Mat<f64>;
    type Gradient = Mat<f64>;
    fn gradient(&self, x: &Mat<f64>) -> Result<Mat<f64>, Error> {
        Ok(Mat::from_fn(4, 1, |i, _| x[(i, 0)] - CENTER[i]))
    }
}

#[test]
fn lbfgs_and_owlqn_recover_analytic_minima() {
    // Starts on, inside, and outside the final orthant exercise projection and
    // the pseudo-gradient's behavior at zero.
    for start in [0.0, -4.0, 4.0] {
        for penalty in [None, Some(0.5), Some(5.0)] {
            let mut solver = LBFGS::new(MoreThuenteLineSearch::new(), 10);
            if let Some(l1) = penalty {
                solver = solver.with_l1_regularization(l1).unwrap();
            }
            let result = Executor::new(Quadratic, solver)
                .configure(|s| s.param(Mat::full(4, 1, start)).max_iters(100))
                .run()
                .unwrap();
            let best = result.state.best_param.unwrap();
            for (i, center) in CENTER.iter().enumerate() {
                let expected = center.signum() * (center.abs() - penalty.unwrap_or(0.0)).max(0.0);
                assert!(
                    (best[(i, 0)] - expected).abs() < 1e-7,
                    "start={start}, penalty={penalty:?}, coefficient={i}"
                );
            }
        }
    }
}

#[test]
fn more_thuente_satisfies_strong_wolfe_conditions() {
    let x = Mat::full(4, 1, 4.0);
    let gradient = Quadratic.gradient(&x).unwrap();
    let direction = faer::Scale(-1.0) * &gradient;
    let derivative = |g: &Mat<f64>| (0..4).map(|i| g[(i, 0)] * direction[(i, 0)]).sum::<f64>();
    let initial_derivative = derivative(&gradient);
    let initial_cost = Quadratic.cost(&x).unwrap();
    let mut search = MoreThuenteLineSearch::new();
    search.search_direction(direction.clone());
    let result = Executor::new(Quadratic, search)
        .configure(|s| s.param(x.clone()).max_iters(100))
        .run()
        .unwrap();
    let point = result.state.param.unwrap();
    let step = (point[(0, 0)] - x[(0, 0)]) / direction[(0, 0)];
    assert!(Quadratic.cost(&point).unwrap() <= initial_cost + 1e-4 * step * initial_derivative);
    assert!(
        derivative(&Quadratic.gradient(&point).unwrap()).abs() <= 0.9 * initial_derivative.abs()
    );
}

#[test]
fn more_thuente_rejects_non_descent_direction() {
    let x = Mat::full(4, 1, 4.0);
    let mut search = MoreThuenteLineSearch::new();
    search.search_direction(Quadratic.gradient(&x).unwrap());
    let result = Executor::new(Quadratic, search)
        .configure(|s| s.param(x).max_iters(10))
        .run();
    assert!(result
        .err()
        .expect("non-descent direction must fail")
        .to_string()
        .contains("descent direction"));
}
