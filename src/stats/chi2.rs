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

// Dense category IDs preserve Series grouping semantics without casting keys.
fn category_ids(series: &Series) -> PolarsResult<(Series, Vec<usize>)> {
    let groups = series.group_tuples(true, false)?;
    let mut first = Vec::with_capacity(groups.len());
    let mut ids = vec![0; series.len()];
    for (id, group) in groups.iter().enumerate() {
        match group {
            GroupsIndicator::Idx((i, indices)) => {
                first.push(i);
                for i in indices.iter() {
                    ids[*i as usize] = id;
                }
            }
            GroupsIndicator::Slice([i, len]) => {
                first.push(i);
                ids[i as usize..(i + len) as usize].fill(id);
            }
        }
    }
    Ok((
        series.take(&IdxCa::from_vec(PlSmallStr::EMPTY, first))?,
        ids,
    ))
}

struct Contingency {
    left: Series,
    right: Series,
    expected: Vec<f64>,
    statistic: f64,
}

fn contingency(inputs: &[Series]) -> PolarsResult<Contingency> {
    polars_ensure!(inputs[0].len() == inputs[1].len(), ShapeMismatch: "inputs must have equal length");
    let (left, left_ids) = category_ids(&inputs[0])?;
    let (right, right_ids) = category_ids(&inputs[1])?;
    let (n1, n2) = (left.len(), right.len());
    let cells = n1
        .checked_mul(n2)
        .ok_or_else(|| PolarsError::ComputeError("contingency table is too large".into()))?;
    let mut observed = vec![0u64; cells];
    let mut rows = vec![0u64; n1];
    let mut cols = vec![0u64; n2];
    let valid_left = left.is_not_null();
    let valid_right = right.is_not_null();
    let mut total = 0u64;
    for (a, b) in left_ids.into_iter().zip(right_ids) {
        // The old left join did not match null keys. Keep null categories in
        // the output/dof, but exclude their observations from the table counts.
        if valid_left.get(a) == Some(true) && valid_right.get(b) == Some(true) {
            observed[a * n2 + b] += 1;
            rows[a] += 1;
            cols[b] += 1;
            total += 1;
        }
    }
    let mut expected = Vec::with_capacity(cells);
    let mut statistic = 0.0;
    for (a, row) in rows.iter().enumerate() {
        for (b, col) in cols.iter().enumerate() {
            let e = (row * col) as f64 / total as f64;
            statistic += (observed[a * n2 + b] as f64 - e).powi(2) / e;
            expected.push(e);
        }
    }
    Ok(Contingency {
        left,
        right,
        expected,
        statistic,
    })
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
    let table = contingency(inputs)?;
    let stats = table.statistic;
    let dof = table.left.len().abs_diff(1) * table.right.len().abs_diff(1);
    let p = _chi2_pvalue(stats, dof)?;
    generic_stats_output(stats, p)
}

#[polars_expr(output_type_func=chi2_full_output)]
fn pl_chi2_full(inputs: &[Series]) -> PolarsResult<Series> {
    let s1_name = inputs[0].name();
    let s2_name = inputs[1].name();

    let table = contingency(inputs)?;
    let n1 = table.left.len();
    let n2 = table.right.len();
    let mut left_indices = Vec::with_capacity(table.expected.len());
    let mut right_indices = Vec::with_capacity(table.expected.len());
    for a in 0..n1 {
        for b in 0..n2 {
            left_indices.push(a as IdxSize);
            right_indices.push(b as IdxSize);
        }
    }
    let mut s1 = table
        .left
        .take(&IdxCa::from_vec(PlSmallStr::EMPTY, left_indices))?
        .into_column();
    let mut s2 = table
        .right
        .take(&IdxCa::from_vec(PlSmallStr::EMPTY, right_indices))?
        .into_column();
    s1.rename(s1_name.clone());
    s2.rename(s2_name.clone());
    let ef = Series::new("E[freq]".into(), table.expected).into_column();
    let stats = table.statistic;
    let dof = n1.abs_diff(1) * n2.abs_diff(1);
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
