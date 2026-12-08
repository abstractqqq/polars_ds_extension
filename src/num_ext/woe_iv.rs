use polars::prelude::*;
use pyo3_polars::derive::polars_expr;

fn woe_output(_: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "woe_output".into(),
        DataType::Struct(vec![
            Field::new("value".into(), DataType::String),
            Field::new("woe".into(), DataType::Float64),
        ]),
    ))
}
fn iv_output(_: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "iv_output".into(),
        DataType::Struct(vec![
            Field::new("value".into(), DataType::String),
            Field::new("iv".into(), DataType::Float64),
        ]),
    ))
}

// Add-one smoothing matches the original WOE/IV formula. Drop null pairs before grouping.
fn get_woe_frame(discrete_col: &Series, target: &Series) -> PolarsResult<DataFrame> {
    let df = df!("value" => discrete_col, "target" => target)?.drop_nulls::<String>(None)?;
    let groups = df.group_by(["value"])?.select(["target"]);
    let sizes: Vec<usize> = groups.get_groups().iter().map(|g| g.len()).collect();
    let aggregated = groups.sum()?;
    let values = aggregated.column("value")?.clone();
    let goods = aggregated.column("target_sum")?.cast(&DataType::Float64)?;
    let goods: Vec<f64> = goods.f64()?.iter().map(|v| v.unwrap_or(0.0)).collect();
    let total_good = goods.iter().sum::<f64>();
    let total_bad = df.height() as f64 - total_good;
    let good_pct: Vec<f64> = goods
        .iter()
        .map(|g| (g + 1.0) / (total_good + 2.0))
        .collect();
    let bad_pct: Vec<f64> = goods
        .iter()
        .zip(&sizes)
        .map(|(g, rows)| (*rows as f64 - g + 1.0) / (total_bad + 2.0))
        .collect();
    let woe: Vec<f64> = good_pct
        .iter()
        .zip(&bad_pct)
        .map(|(g, b)| (g / b).ln())
        .collect();
    DataFrame::new(
        sizes.len(),
        vec![
            values,
            Series::new("good_pct".into(), good_pct).into(),
            Series::new("bad_pct".into(), bad_pct).into(),
            Series::new("woe".into(), woe).into(),
        ],
    )
}

#[polars_expr(output_type_func=woe_output)]
fn pl_woe_discrete(inputs: &[Series]) -> PolarsResult<Series> {
    Ok(get_woe_frame(&inputs[0], &inputs[1])?
        .select(["value", "woe"])?
        .into_struct("woe_output".into())
        .into_series())
}

#[polars_expr(output_type_func=iv_output)]
fn pl_iv(inputs: &[Series]) -> PolarsResult<Series> {
    let df = get_woe_frame(&inputs[0], &inputs[1])?;
    let iv: Vec<f64> = df
        .column("good_pct")?
        .f64()?
        .into_no_null_iter()
        .zip(df.column("bad_pct")?.f64()?.into_no_null_iter())
        .zip(df.column("woe")?.f64()?.into_no_null_iter())
        .map(|((g, b), w)| (g - b) * w)
        .collect();
    Ok(DataFrame::new(
        df.height(),
        vec![
            df.column("value")?.clone(),
            Series::new("iv".into(), iv).into_column(),
        ],
    )?
    .into_struct("iv_output".into())
    .into_series())
}
