mod linear;
mod num_ext;
mod pymodels;
mod stats_utils;
mod utils;

use pyo3::{
    pymodule,
    types::{PyModule, PyModuleMethods},
    wrap_pyfunction, Bound, PyResult, Python,
};

#[pymodule]
#[pyo3(name = "_polars_ds")]
fn _polars_ds(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<pymodels::py_lr::PyLR>()?;
    m.add_class::<pymodels::py_lr::PyElasticNet>()?;
    m.add_class::<pymodels::py_lr::PyOnlineLR>()?;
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
