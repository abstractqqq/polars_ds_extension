#![feature(float_gamma)]

mod arkadia;
mod linear;
mod num_ext;
mod pymodels;
mod stats;
mod stats_utils;
mod str_ext;
mod utils;

use pyo3::{
    pymodule,
    types::{PyModule, PyModuleMethods},
    wrap_pyfunction, Bound, PyResult, Python,
};

// Parse once during expression construction with the same rules/precision as
// runtime null-policy handling. Column filling itself executes in host Polars.
#[pyo3::pyfunction]
fn _lin_reg_fill_value(policy: &str, use_f64: bool) -> Option<f64> {
    if use_f64 {
        match linear::NullPolicy::<f64>::try_from(policy).ok()? {
            linear::NullPolicy::FILL(value) => Some(value),
            _ => None,
        }
    } else {
        match linear::NullPolicy::<f32>::try_from(policy).ok()? {
            linear::NullPolicy::FILL(value) => Some(f64::from(value)),
            _ => None,
        }
    }
}

#[pymodule]
#[pyo3(name = "_polars_ds")]
fn _polars_ds(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_lin_reg_fill_value, m)?)?;
    m.add_class::<pymodels::py_lr::PyLR>()?;
    m.add_class::<pymodels::py_lr::PyElasticNet>()?;
    m.add_class::<pymodels::py_lr::PyOnlineLR>()?;
    m.add_class::<pymodels::py_glm::PyGLM>()?;
    m.add_class::<pymodels::py_mixed::PyMixedModel>()?;
    m.add_class::<pymodels::numpy_faer::PyFaerMat>()?;
    m.add_class::<pymodels::numpy_faer::PyArr>()?;
    m.add_function(wrap_pyfunction!(
        pymodels::py_stats::student_t_two_sided_pvalue,
        m
    )?)?;
    Ok(())
}

use pyo3_polars::PolarsAllocator;
#[global_allocator]
static ALLOC: PolarsAllocator = PolarsAllocator::new();
