use super::simple_stats_output;
use crate::stats_utils::beta::fisher_snedecor_sf;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;

/// One-way ANOVA: between-group sum of squares / within-group sum of squares,
/// scaled by their degrees of freedom. Group sizes include null observations,
/// matching the previous expression implementation.
#[polars_expr(output_type_func=simple_stats_output)]
fn pl_f_test(inputs: &[Series]) -> PolarsResult<Series> {
    let columns = inputs
        .iter()
        .enumerate()
        .map(|(i, s)| Column::new(i.to_string().into(), s))
        .collect();
    let df = DataFrame::new(inputs[0].len(), columns)?;
    let groups = df.group_by(["0"])?;
    let sizes: Vec<f64> = groups.get_groups().iter().map(|g| g.len() as f64).collect();
    let classes = groups.keys();
    let n_classes = (classes[0].len() - classes[0].null_count()) as u32;
    let n_samples = df.height() as u32;
    polars_ensure!(n_classes > 1 && n_samples > 1, ComputeError:
        "f-stats requires more than 1 class and more than 1 sample");
    let df_between = n_classes.abs_diff(1) as f64;
    let df_within = n_samples.abs_diff(n_classes) as f64;
    let mut statistics = Vec::with_capacity(inputs.len() - 1);
    let mut pvalues = Vec::with_capacity(inputs.len() - 1);
    for i in 1..inputs.len() {
        // Preserve the original native sum/variance dtypes before converting
        // aggregate values to Float64 for the final ANOVA calculation.
        let name = i.to_string();
        let feature = groups.clone().select([name.as_str()]);
        let sums_frame = feature.sum()?;
        let native_sums = sums_frame.column(&format!("{name}_sum"))?;
        let total = native_sums
            .as_materialized_series()
            .sum_reduce()?
            .value()
            .extract::<f64>()
            .unwrap_or(0.0);
        let sums = native_sums.cast(&DataType::Float64)?;
        let sums = sums.f64()?;
        let variances = feature.var(0)?;
        let variances = variances
            .column(&format!("{name}_agg_var"))?
            .cast(&DataType::Float64)?;
        let mean = total / n_samples as f64;
        let within: f64 = variances
            .f64()?
            .iter()
            .zip(&sizes)
            .filter_map(|(variance, n)| variance.map(|v| v * n))
            .sum();
        let between: f64 = sums
            .iter()
            .zip(&sizes)
            .filter_map(|(sum, n)| sum.map(|s| (s / n - mean).powi(2) * n))
            .sum();
        let statistic = (between / within) * (df_within / df_between);
        statistics.push(statistic);
        pvalues.push(fisher_snedecor_sf(statistic, df_between, df_within).unwrap_or(f64::NAN));
    }
    Ok(df!("statistic" => statistics, "pvalue" => pvalues)?
        .into_struct("f-test".into())
        .into_series())
}
