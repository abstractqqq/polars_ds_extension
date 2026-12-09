use foldhash::{HashMap, HashMapExt};
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;

fn psi_report_output(_: &[Field]) -> PolarsResult<Field> {
    let breakpoints = Field::new("<=".into(), DataType::Float64);
    let baseline_pct = Field::new("baseline_pct".into(), DataType::Float64);
    let actual_pct = Field::new("actual_pct".into(), DataType::Float64);
    let psi_bins = Field::new("psi_bin".into(), DataType::Float64);
    let v: Vec<Field> = vec![breakpoints, baseline_pct, actual_pct, psi_bins];
    Ok(Field::new("psi_report".into(), DataType::Struct(v)))
}

fn psi_discrete_report_output(fields: &[Field]) -> PolarsResult<Field> {
    let categories = vec![
        Field::new("baseline_category".into(), fields[2].dtype().clone()),
        Field::new("actual_category".into(), fields[0].dtype().clone()),
        Field::new("baseline_pct".into(), DataType::Float64),
        Field::new("actual_pct".into(), DataType::Float64),
        Field::new("psi_bin".into(), DataType::Float64),
    ];
    Ok(Field::new(
        "psi_report".into(),
        DataType::Struct(categories),
    ))
}

/// Count right-closed bins. Host wrappers filter non-finite/null data and
/// append +inf; validate that contract instead of indexing past the histogram.
fn psi_with_bps_helper(s: &Float64Chunked, bp: &[f64]) -> PolarsResult<Vec<u32>> {
    if bp.is_empty() && s.is_empty() {
        return Ok(Vec::new());
    }
    polars_ensure!(!bp.is_empty() && bp.last() == Some(&f64::INFINITY)
        && bp.windows(2).all(|v| v[0] < v[1]), ComputeError:
        "PSI breakpoints must be strictly increasing and end with infinity");
    let mut counts = vec![0u32; bp.len()];
    // A direct histogram avoids sorting observations or allocating row groups.
    // partition_point chooses the first boundary >= value (right-closed).
    for value in s.iter().flatten() {
        polars_ensure!(!value.is_nan(), ComputeError: "PSI data must not contain NaN");
        counts[bp.partition_point(|b| *b < value)] += 1;
    }
    Ok(counts)
}

fn psi_fields(baseline: &[f64], actual: &[f64]) -> [Series; 3] {
    let bsum = baseline.iter().sum::<f64>();
    let asum = actual.iter().sum::<f64>();
    // Comparisons preserve NaN for empty sample totals, unlike f64::max.
    let clip = |v: f64| if v < 0.0001 { 0.0001 } else { v };
    let b: Vec<f64> = baseline.iter().map(|v| clip(v / bsum)).collect();
    let a: Vec<f64> = actual.iter().map(|v| clip(v / asum)).collect();
    let psi: Vec<f64> = b
        .iter()
        .zip(&a)
        .map(|(b, a)| (b - a) * (b / a).ln())
        .collect();
    [
        Series::new("baseline_pct".into(), b),
        Series::new("actual_pct".into(), a),
        Series::new("psi_bin".into(), psi),
    ]
}

fn psi_report(bp: &[f64], baseline: &[u32], actual: &[u32]) -> PolarsResult<Series> {
    polars_ensure!(bp.len() == baseline.len() && bp.len() == actual.len(), ShapeMismatch: "PSI bin/count lengths must match");
    let b: Vec<f64> = baseline.iter().map(|v| f64::from(*v)).collect();
    let a: Vec<f64> = actual.iter().map(|v| f64::from(*v)).collect();
    let fields = psi_fields(&b, &a);
    let boundaries = Series::new("<=".into(), bp);
    Ok(StructChunked::from_series(
        PlSmallStr::EMPTY,
        bp.len(),
        [&boundaries, &fields[0], &fields[1], &fields[2]].into_iter(),
    )?
    .into_series())
}

/// Computs PSI with custom breakpoints and returns a report
#[polars_expr(output_type_func=psi_report_output)]
fn pl_psi_w_bps(inputs: &[Series]) -> PolarsResult<Series> {
    let data1 = inputs[0].f64()?;
    let data2 = inputs[1].f64()?;
    let breakpoints = inputs[2].f64()?;

    let binding_bp = breakpoints.rechunk();
    let bp = binding_bp.cont_slice()?;

    let c1 = psi_with_bps_helper(data1, bp)?;
    let c2 = psi_with_bps_helper(data2, bp)?;

    psi_report(bp, &c1, &c2)
}

/// Numeric PSI report
#[polars_expr(output_type_func=psi_report_output)]
fn pl_psi_report(inputs: &[Series]) -> PolarsResult<Series> {
    // The new data
    let new = inputs[0].f64()?;
    // The breaks learned from baseline/reference
    let brk = inputs[1].f64()?;
    // The cnts for the baseline/reference
    let cnt = inputs[2].u32()?;

    let binding_brk = brk.rechunk();
    let ref_brk = binding_brk.cont_slice()?;
    let binding_cnt = cnt.rechunk();
    let ref_cnt = binding_cnt.cont_slice()?;

    let new_cnt = psi_with_bps_helper(new, ref_brk)?;
    psi_report(ref_brk, ref_cnt, &new_cnt)
}

// value_counts tables have one row per key. Match string keys directly;
// native Series grouping handles other dtypes without casting their keys.
fn psi_category_indices(
    actual: &Series,
    baseline: &Series,
) -> PolarsResult<(Vec<Option<IdxSize>>, Vec<Option<IdxSize>>)> {
    if let (Ok(actual), Ok(baseline)) = (actual.str(), baseline.str()) {
        let mut lookup = HashMap::with_capacity(baseline.len());
        for (i, key) in baseline.iter().enumerate() {
            if let Some(key) = key {
                lookup.insert(key, i as IdxSize);
            }
        }
        let mut matched = vec![false; baseline.len()];
        let mut ai = Vec::with_capacity(actual.len() + baseline.len());
        let mut bi = Vec::with_capacity(actual.len() + baseline.len());
        for (i, key) in actual.iter().enumerate() {
            let other = key.and_then(|k| lookup.get(k).copied());
            if let Some(b) = other {
                matched[b as usize] = true;
            }
            ai.push(Some(i as IdxSize));
            bi.push(other);
        }
        for (i, matched) in matched.into_iter().enumerate() {
            if !matched {
                ai.push(None);
                bi.push(Some(i as IdxSize));
            }
        }
        return Ok((ai, bi));
    }
    let mut categories = actual.clone();
    categories.append(&baseline)?;
    let groups = categories.group_tuples(true, false)?;
    let n_actual = actual.len();
    let mut ai = Vec::with_capacity(categories.len());
    let mut bi = Vec::with_capacity(categories.len());
    let nulls = categories.is_null();
    for group in groups.iter() {
        let mut left = None;
        let mut right = None;
        let mut first = 0;
        let mut record = |index: IdxSize| -> PolarsResult<()> {
            first = index;
            let slot = if (index as usize) < n_actual {
                &mut left
            } else {
                &mut right
            };
            polars_ensure!(slot.is_none(), ComputeError: "PSI category tables must contain unique keys");
            *slot = Some(if (index as usize) < n_actual {
                index
            } else {
                index - n_actual as IdxSize
            });
            Ok(())
        };
        match group {
            GroupsIndicator::Idx((_, indices)) => {
                for &index in indices.iter() {
                    record(index)?;
                }
            }
            GroupsIndicator::Slice([first, len]) => {
                for index in first..first + len {
                    record(index)?;
                }
            }
        }
        if nulls.get(first as usize) == Some(true) && left.is_some() && right.is_some() {
            ai.push(left);
            bi.push(None);
            ai.push(None);
            bi.push(right);
        } else {
            ai.push(left);
            bi.push(right);
        }
    }
    Ok((ai, bi))
}

/// Discrete PSI report
#[polars_expr(output_type_func=psi_discrete_report_output)]
fn pl_psi_discrete_report(inputs: &[Series]) -> PolarsResult<Series> {
    polars_ensure!(inputs[0].len() == inputs[1].len() && inputs[2].len() == inputs[3].len(), ShapeMismatch: "PSI category/count lengths must match");
    polars_ensure!(inputs[0].dtype() == inputs[2].dtype(), SchemaMismatch: "PSI category dtypes must match");
    // Nulls remain separate unmatched rows, as in the historical full join.
    let (ai, bi) = psi_category_indices(&inputs[0], &inputs[2])?;
    let ai = IdxCa::from_iter_options(PlSmallStr::EMPTY, ai.into_iter());
    let bi = IdxCa::from_iter_options(PlSmallStr::EMPTY, bi.into_iter());
    let mut actual = inputs[0].take(&ai)?;
    let mut baseline = inputs[2].take(&bi)?;
    actual.rename("actual_category".into());
    baseline.rename("baseline_category".into());
    let ac = inputs[1].cast(&DataType::Float64)?.take(&ai)?;
    let bc = inputs[3].cast(&DataType::Float64)?.take(&bi)?;
    let a: Vec<f64> = ac.f64()?.iter().map(|v| v.unwrap_or(0.0)).collect();
    let b: Vec<f64> = bc.f64()?.iter().map(|v| v.unwrap_or(0.0)).collect();
    let metrics = psi_fields(&b, &a);
    Ok(StructChunked::from_series(
        PlSmallStr::EMPTY,
        ai.len(),
        [&baseline, &actual, &metrics[0], &metrics[1], &metrics[2]].into_iter(),
    )?
    .into_series())
}
