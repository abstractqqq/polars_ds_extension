use super::simple_stats_output;
use crate::stats_utils::normal;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;

fn _xi_corr(inputs: &[Series]) -> PolarsResult<Series> {
    // Input 0 should be x.rank(method="random")
    // Input 1 should be y.rank(method="max").cast(pl.Float64).alias("r")
    // Input 2 should be (-y).rank(method="max").cast(pl.Float64).alias("l")

    polars_ensure!(inputs.iter().all(|s| s.len() == inputs[0].len()), ShapeMismatch: "inputs must have equal length");
    let l = inputs[2].f64()?;
    let n = inputs[0].len() as f64;
    let differences: f64 = if !inputs[0].has_nulls() {
        // Random ranks are a permutation of 1..=n. Scatter y ranks directly
        // into x order in O(n), avoiding a comparison sort and gather indices.
        let mut ordered = vec![f64::NAN; inputs[0].len()];
        for (rank, value) in inputs[0]
            .u32()?
            .into_no_null_iter()
            .zip(inputs[1].f64()?.iter())
        {
            polars_ensure!(rank > 0 && rank as usize <= ordered.len(), ComputeError: "Xi requires ordinal x ranks");
            ordered[rank as usize - 1] = value.unwrap_or(f64::NAN);
        }
        ordered
            .windows(2)
            .filter_map(|w| {
                let d = (w[1] - w[0]).abs();
                if d.is_nan() {
                    None
                } else {
                    Some(d)
                }
            })
            .sum()
    } else {
        // Preserve the host sort's null tie ordering for nullable x ranks.
        let order = inputs[0].arg_sort(SortOptions::default());
        let sorted = inputs[1].take(&order)?;
        let r = sorted.f64()?;
        r.iter()
            .zip(r.iter().skip(1))
            .filter_map(|(a, b)| Some((b? - a?).abs()))
            .sum()
    };
    let denominator: f64 = l.iter().flatten().map(|v| v * (n - v)).sum();
    Ok(Series::new(
        "statistic".into(),
        [1.0 - (n / 2.0) * differences / denominator],
    ))
}

#[polars_expr(output_type=Float64)]
pub fn pl_xi_corr(inputs: &[Series]) -> PolarsResult<Series> {
    _xi_corr(inputs)
}

#[polars_expr(output_type_func=simple_stats_output)]
pub fn pl_xi_corr_w_p(inputs: &[Series]) -> PolarsResult<Series> {
    let n = inputs[0].len();
    let corr = _xi_corr(inputs)?;
    let p: f64 = if n < 30 {
        f64::NAN
    } else {
        let sqrt_n = (n as f64).sqrt();
        let c = corr.f64().unwrap();
        let c = c.get(0).unwrap();
        // Two sided
        normal::sf_unchecked(sqrt_n * c.abs() / (0.4f64).sqrt(), 0., 1.0) * 2.0
    };
    let p = Series::new("pvalue".into(), &[p]);
    let out = StructChunked::from_series("xi_corr".into(), 1, [&corr, &p].into_iter())?;
    Ok(out.into_series())
}
