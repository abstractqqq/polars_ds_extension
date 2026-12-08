mod linear;
mod num_ext;
mod stats_utils;
mod utils;

use pyo3::{pymodule, types::PyModule, Bound, PyResult};

#[pymodule]
#[pyo3(name = "_polars_ds")]
fn _polars_ds(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}

use pyo3_polars::PolarsAllocator;
#[global_allocator]
static ALLOC: PolarsAllocator = PolarsAllocator::new();
