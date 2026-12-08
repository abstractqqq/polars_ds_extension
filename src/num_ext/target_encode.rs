use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

fn target_encode_output(_: &[Field]) -> PolarsResult<Field> {
    let values = Field::new("value".into(), DataType::String);
    let to = Field::new("to".into(), DataType::Float64);
    let v: Vec<Field> = vec![values, to];
    Ok(Field::new("target_encoded".into(), DataType::Struct(v)))
}

#[derive(Deserialize, Debug)]
pub(crate) struct TargetEncodeKwargs {
    pub(crate) min_samples_leaf: f64,
    pub(crate) smoothing: f64,
}

#[inline(always)]
fn get_target_encode_frame(
    discrete_col: &Series,
    target: &Series,
    target_mean: f64,
    min_samples_leaf: f64,
    smoothing: f64,
) -> PolarsResult<DataFrame> {
    let df = df!(
        "value" => discrete_col.cast(&DataType::String)?,
        "target" => target
    )?;

    let df = df.drop_nulls::<String>(None)?;
    let groups = df.group_by(["value"])?.select(["target"]);
    let sizes: Vec<usize> = groups.get_groups().iter().map(|g| g.len()).collect();
    let aggregated = groups.mean()?;
    let values = aggregated.column("value")?.clone();
    let means = aggregated.column("target_mean")?.cast(&DataType::Float64)?;
    let encoded: Vec<Option<f64>> = means
        .f64()?
        .iter()
        .zip(&sizes)
        .map(|(p, n)| {
            let alpha = 1.0 / (1.0 + (-(*n as f64 - min_samples_leaf) / smoothing).exp());
            p.map(|p| alpha * p + (1.0 - alpha) * target_mean)
        })
        .collect();
    DataFrame::new(
        sizes.len(),
        vec![values, Series::new("to".into(), encoded).into_column()],
    )
}

#[polars_expr(output_type_func=target_encode_output)]
fn pl_target_encode(inputs: &[Series], kwargs: TargetEncodeKwargs) -> PolarsResult<Series> {
    // Inputs[0] and inputs[1] are the string column and the target respectively

    let target_mean = inputs[2].f64()?;
    let target_mean = target_mean.get(0).unwrap();

    let min_samples_leaf = kwargs.min_samples_leaf;
    let smoothing = kwargs.smoothing;

    let encoding_frame = get_target_encode_frame(
        &inputs[0],
        &inputs[1],
        target_mean,
        min_samples_leaf,
        smoothing,
    )?;

    Ok(encoding_frame
        .into_struct("target_encoded".into())
        .into_series())
}
