use ordered_float::OrderedFloat;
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

/// Computes counts in each bucket given by the breakpoints in
/// a PSI computation. This returns the count for the first series
/// and the count for the second series.
/// This assumes the breakpoints (bp)'s last value is always INF
#[inline(always)]
fn psi_with_bps_helper(s: &Float64Chunked, bp: &[f64]) -> Vec<u32> {
    // s: data
    // bp: breakpoints

    // safe, data at this stage is gauranteed to be finite
    let bp = unsafe { std::mem::transmute::<&[f64], &[OrderedFloat<f64>]>(bp) };

    let mut c = vec![0u32; bp.len()];
    for arr in s.downcast_iter() {
        let chunk_slice: &[f64] = arr.values();
        let chunk_ordered: &[OrderedFloat<f64>] =
            unsafe { std::mem::transmute::<&[f64], &[OrderedFloat<f64>]>(chunk_slice) };
        for x in chunk_ordered {
            match bp.binary_search(x) {
                Ok(j) => c[j] += 1,
                Err(k) => c[k] += 1,
            }
        }
    }
    c
}

/// Helper function to create PSI reports for numeric PSI computations.
#[inline(always)]
fn add_psi_columns(frame: &mut DataFrame, baseline: &str, actual: &str) -> PolarsResult<()> {
    let b = frame.column(baseline)?.cast(&DataType::Float64)?;
    let a = frame.column(actual)?.cast(&DataType::Float64)?;
    let b = b.f64()?.fill_null_with_values(0.0)?;
    let a = a.f64()?.fill_null_with_values(0.0)?;
    let bsum = b.sum().unwrap_or(0.0);
    let asum = a.sum().unwrap_or(0.0);
    // A comparison rather than f64::max preserves NaN when a sample total is zero.
    let clip = |v: f64| if v < 0.0001 { 0.0001 } else { v };
    let bp: Vec<f64> = b.into_no_null_iter().map(|v| clip(v / bsum)).collect();
    let ap: Vec<f64> = a.into_no_null_iter().map(|v| clip(v / asum)).collect();
    let psi: Vec<f64> = bp
        .iter()
        .zip(&ap)
        .map(|(b, a)| (b - a) * (b / a).ln())
        .collect();
    frame.with_column(Series::new("baseline_pct".into(), bp).into_column())?;
    frame.with_column(Series::new("actual_pct".into(), ap).into_column())?;
    frame.with_column(Series::new("psi_bin".into(), psi).into_column())?;
    Ok(())
}

fn psi_frame(bp: &[f64], bp_name: &str, cnt1: &[u32], cnt2: &[u32]) -> PolarsResult<DataFrame> {
    let mut frame = df!(bp_name => bp, "cnt_baseline" => cnt1, "cnt_actual" => cnt2)?;
    add_psi_columns(&mut frame, "cnt_baseline", "cnt_actual")?;
    frame.select([bp_name, "baseline_pct", "actual_pct", "psi_bin"])
}

/// Computs PSI with custom breakpoints and returns a report
#[polars_expr(output_type_func=psi_report_output)]
fn pl_psi_w_bps(inputs: &[Series]) -> PolarsResult<Series> {
    let data1 = inputs[0].f64().unwrap();
    let data2 = inputs[1].f64().unwrap();
    let breakpoints = inputs[2].f64().unwrap();

    let binding_bp = breakpoints.rechunk();
    let bp = binding_bp.cont_slice().unwrap();

    let c1 = psi_with_bps_helper(data1, bp);
    let c2 = psi_with_bps_helper(data2, bp);

    let psi_report = psi_frame(bp, "<=", &c1, &c2)?;
    Ok(psi_report.into_struct("".into()).into_series())
}

/// Numeric PSI report
#[polars_expr(output_type_func=psi_report_output)]
fn pl_psi_report(inputs: &[Series]) -> PolarsResult<Series> {
    // The new data
    let new = inputs[0].f64().unwrap();
    // The breaks learned from baseline/reference
    let brk = inputs[1].f64().unwrap();
    // The cnts for the baseline/reference
    let cnt = inputs[2].u32().unwrap();

    let binding_brk = brk.rechunk();
    let ref_brk = binding_brk.cont_slice().unwrap();
    let binding_cnt = cnt.rechunk();
    let ref_cnt = binding_cnt.cont_slice().unwrap();

    let new_cnt = psi_with_bps_helper(new, ref_brk);
    let psi_report = psi_frame(ref_brk, "<=", ref_cnt, &new_cnt)?;

    Ok(psi_report.into_struct("".into()).into_series())
}

/// Discrete PSI report
#[polars_expr(output_type_func=psi_discrete_report_output)]
fn pl_psi_discrete_report(inputs: &[Series]) -> PolarsResult<Series> {
    let df1 = df!(
        "actual_cat" => &inputs[0], // data cats
        "actual_cnt" => &inputs[1], // data cnt
    )?;
    let df2 = df!(
        "baseline_cat" => &inputs[2], // ref cats
        "baseline_cnt" => &inputs[3], // ref cnt
    )?;

    let mut frame = df1.join(
        &df2,
        ["actual_cat"],
        ["baseline_cat"],
        JoinArgs::new(JoinType::Full),
        None,
    )?;
    add_psi_columns(&mut frame, "baseline_cnt", "actual_cnt")?;
    frame.rename("baseline_cat", "baseline_category".into())?;
    frame.rename("actual_cat", "actual_category".into())?;
    let psi_report = frame.select([
        "baseline_category",
        "actual_category",
        "baseline_pct",
        "actual_pct",
        "psi_bin",
    ])?;

    Ok(psi_report.into_struct("".into()).into_series())
}
