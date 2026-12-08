use crate::utils::eager::{group_counts, group_indices};
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;

#[polars_expr(output_type=Float64)]
fn pl_conditional_entropy(inputs: &[Series]) -> PolarsResult<Series> {
    let df = df!("x" => &inputs[0], "y" => &inputs[1])?;
    let counts = group_counts(&df, &["x", "y"])?;
    let count = counts.column("cnt")?.idx()?;
    let total = count.sum().unwrap_or(0) as f64;
    let mut entropy = 0.0;
    for group in group_indices(&counts, &["y"])? {
        let joint_counts = count.take(&group)?;
        let marginal = joint_counts.sum().unwrap_or(0) as f64;
        entropy -= joint_counts
            .into_no_null_iter()
            .map(|n| {
                let n = n as f64;
                (n / total) * (n / marginal).ln()
            })
            .sum::<f64>();
    }
    Ok(Series::new("H(x|y)".into(), [entropy]))
}
