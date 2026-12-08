use super::{generic_stats_output, simple_stats_output};
use crate::stats_utils::gamma;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;

fn chi2_full_output(fields: &[Field]) -> PolarsResult<Field> {
    let s = Field::new("statistic".into(), DataType::Float64);
    let p = Field::new("pvalue".into(), DataType::Float64);
    let dof = Field::new("dof".into(), DataType::UInt32);
    let f1 = fields[0].clone();
    let f2 = fields[1].clone();
    let ef = Field::new("E[freq]".into(), DataType::Float64);
    let v: Vec<Field> = vec![s, p, dof, f1, f2, ef];
    Ok(Field::new("chi2_full".into(), DataType::Struct(v)))
}

fn _chi2_helper(inputs: &[Series]) -> PolarsResult<(DataFrame, usize, usize)> {
    let u1 = inputs[0].unique()?;
    let u2 = inputs[1].unique()?;
    let (n1, n2) = (u1.len(), u2.len());
    let cross =
        df!("s1" => u1)?.cross_join(&df!("s2" => u2)?, None, None, MaintainOrderJoin::None)?;
    let mut counts = crate::utils::eager::group_counts(
        &df!("s1" => &inputs[0], "s2" => &inputs[1])?,
        &["s1", "s2"],
    )?;
    counts.rename("cnt", "ob".into())?;
    let mut frame = cross.join(
        &counts,
        ["s1", "s2"],
        ["s1", "s2"],
        JoinArgs::new(JoinType::Left),
        None,
    )?;
    let observed = frame
        .column("ob")?
        .cast(&DataType::UInt64)?
        .u64()?
        .fill_null_with_values(0)?;
    let total = observed.sum().unwrap_or(0) as f64;
    let mut margins = Vec::with_capacity(2);
    for key in ["s1", "s2"] {
        let mut marginal = vec![0u64; frame.height()];
        for group in crate::utils::eager::group_indices(&frame, &[key])? {
            let sum = observed.take(&group)?.sum().unwrap_or(0);
            for index in group.into_no_null_iter() {
                marginal[index as usize] = sum;
            }
        }
        margins.push(marginal);
    }
    let expected: Vec<f64> = margins[0]
        .iter()
        .zip(&margins[1])
        .map(|(a, b)| (a * b) as f64 / total)
        .collect();
    frame.with_column(observed.into_series().into_column())?;
    frame.with_column(Series::new("ex".into(), expected).into_column())?;
    Ok((frame, n1, n2))
}

fn chi2_statistic(frame: &DataFrame) -> PolarsResult<f64> {
    Ok(frame
        .column("ob")?
        .u64()?
        .into_no_null_iter()
        .zip(frame.column("ex")?.f64()?.into_no_null_iter())
        .map(|(observed, expected)| (observed as f64 - expected).powi(2) / expected)
        .sum())
}

fn _chi2_pvalue(stats: f64, dof: usize) -> PolarsResult<f64> {
    // The p value for chi2
    let p = if stats.is_nan() {
        f64::NAN
    } else {
        let (shape, rate) = (dof as f64 / 2., 0.5);
        let p = gamma::sf(stats, shape, rate).map_err(|e| PolarsError::ComputeError(e.into()));
        p?
    };
    Ok(p)
}

#[polars_expr(output_type_func=simple_stats_output)]
fn pl_chi2(inputs: &[Series]) -> PolarsResult<Series> {
    let (df, u1_len, u2_len) = _chi2_helper(inputs)?;

    let stats = chi2_statistic(&df)?;
    // Compute p value. It is a special case of Gamma distribution
    let dof = u1_len.abs_diff(1) * u2_len.abs_diff(1);
    let p = _chi2_pvalue(stats, dof)?;
    generic_stats_output(stats, p)
}

#[polars_expr(output_type_func=chi2_full_output)]
fn pl_chi2_full(inputs: &[Series]) -> PolarsResult<Series> {
    let s1_name = inputs[0].name();
    let s2_name = inputs[1].name();

    let (df, u1_len, u2_len) = _chi2_helper(inputs)?;
    let mut s1 = df.column("s1")?.clone();
    s1.rename(s1_name.clone());
    let mut s2 = df.column("s2")?.clone();
    s2.rename(s2_name.clone());
    let mut ef = df.column("ex")?.clone();
    ef.rename("E[freq]".into());
    let stats = chi2_statistic(&df)?;
    let dof = u1_len.abs_diff(1) * u2_len.abs_diff(1);
    let p = _chi2_pvalue(stats, dof)?;
    let stats_column = Column::new_scalar("statistic".into(), stats.into(), 1);
    let pval_column = Column::new_scalar("pvalue".into(), p.into(), 1);
    let dof_column = Column::new_scalar("dof".into(), (dof as u32).into(), 1);

    let ca = StructChunked::from_columns(
        "chi2_full".into(),
        ef.len(),
        &[stats_column, pval_column, dof_column, s1, s2, ef],
    )?;
    Ok(ca.into_series())
}
