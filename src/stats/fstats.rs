use super::simple_stats_output;
use crate::stats_utils::beta::fisher_snedecor_sf;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use pyo3_polars::export::polars_core::{runtime::RAYON as POOL, utils::rayon::prelude::*};

/// One-way ANOVA: between-group sum of squares / within-group sum of squares,
/// scaled by their degrees of freedom. Group sizes include null observations,
/// matching the previous expression implementation.
#[polars_expr(output_type_func=simple_stats_output)]
fn pl_f_test(inputs: &[Series]) -> PolarsResult<Series> {
    let n_samples = inputs[0].len() as u32;
    polars_ensure!(inputs.iter().all(|s| s.len() == n_samples as usize), ShapeMismatch: "inputs must have equal length");
    let groups = inputs[0].group_tuples(true, false)?;
    let sizes: Vec<f64> = groups.iter().map(|g| g.len() as f64).collect();
    let n_classes = (groups.len() - usize::from(inputs[0].has_nulls())) as u32;
    polars_ensure!(n_classes > 1 && n_samples > 1, ComputeError:
        "f-stats requires more than 1 class and more than 1 sample");
    let df_between = n_classes.abs_diff(1) as f64;
    let df_within = n_samples.abs_diff(n_classes) as f64;
    // Independent feature reductions share the existing Polars pool, avoiding
    // serial scheduling of eight separate aggregations without a lazy planner.
    let reduce = |feature: &Series| -> PolarsResult<(f64, f64)> {
        // Preserve the original native sum/variance dtypes before converting
        // aggregate values to Float64 for the final ANOVA calculation.
        // SAFETY: groups come from the class Series; every feature has the
        // same validated length. These kernels preserve native reduction dtypes.
        let native_sums = unsafe { feature.agg_sum(&groups) };
        let total = native_sums
            .sum_reduce()?
            .value()
            .extract::<f64>()
            .unwrap_or(0.0);
        let sums = native_sums.cast(&DataType::Float64)?;
        let sums = sums.f64()?;
        let variances = unsafe { feature.agg_var(&groups, 0) }.cast(&DataType::Float64)?;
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
        Ok((
            statistic,
            fisher_snedecor_sf(statistic, df_between, df_within).unwrap_or(f64::NAN),
        ))
    };
    // Large native reductions already parallelize internally. Extra feature
    // tasks regressed the million-row case; keep them for moderate workloads.
    let results = if inputs.len() > 2 && inputs[0].len() <= 100_000 {
        POOL.install(|| {
            inputs[1..]
                .par_iter()
                .map(reduce)
                .collect::<PolarsResult<Vec<_>>>()
        })?
    } else {
        inputs[1..]
            .iter()
            .map(reduce)
            .collect::<PolarsResult<Vec<_>>>()?
    };

    let (statistics, pvalues): (Vec<f64>, Vec<f64>) = results.into_iter().unzip();
    let fields = [
        Series::new("statistic".into(), statistics),
        Series::new("pvalue".into(), pvalues),
    ];
    Ok(StructChunked::from_series("f-test".into(), fields[0].len(), fields.iter())?.into_series())
}
