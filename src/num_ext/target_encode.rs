use super::category_counts::binary_category_counts;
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

#[polars_expr(output_type_func=target_encode_output)]
fn pl_target_encode(inputs: &[Series], kwargs: TargetEncodeKwargs) -> PolarsResult<Series> {
    polars_ensure!(inputs[0].len() == inputs[1].len(), ShapeMismatch: "inputs must have equal length");
    let target_mean = inputs[2]
        .f64()?
        .get(0)
        .ok_or_else(|| PolarsError::ComputeError("target mean is empty".into()))?;
    let values = inputs[0].cast(&DataType::String)?;
    // Small calls and single-threaded low-cardinality inputs use exact binary
    // totals without row-index groups. Other inputs retain native Series means.
    if let Some(counts) = binary_category_counts(values.str()?, &inputs[1])? {
        let encoded: Vec<f64> = counts
            .positives
            .iter()
            .zip(&counts.sizes)
            .map(|(&positive, &count)| {
                let alpha = 1.0
                    / (1.0 + (-(count as f64 - kwargs.min_samples_leaf) / kwargs.smoothing).exp());
                alpha * (positive as f64 / count as f64) + (1.0 - alpha) * target_mean
            })
            .collect();
        let fields = [
            Series::new("value".into(), counts.values),
            Series::new("to".into(), encoded),
        ];
        return Ok(StructChunked::from_series(
            "target_encoded".into(),
            fields[0].len(),
            fields.iter(),
        )?
        .into_series());
    }
    let mask = &values.is_not_null() & &inputs[1].is_not_null();
    let values = values.filter(&mask)?;
    let target = inputs[1].filter(&mask)?;
    let groups = values.group_tuples(true, false)?;
    // SAFETY: both Series were filtered with the same mask, so groups index
    // the target correctly, including sliced and chunked inputs.
    let means = unsafe { target.agg_mean(&groups) }.cast(&DataType::Float64)?;
    let mut first = Vec::with_capacity(groups.len());
    let encoded: Vec<Option<f64>> = groups
        .iter()
        .zip(means.f64()?.iter())
        .map(|(g, mean)| {
            first.push(match g {
                GroupsIndicator::Idx((i, _)) => i,
                GroupsIndicator::Slice([i, _]) => i,
            });
            let alpha = 1.0
                / (1.0 + (-(g.len() as f64 - kwargs.min_samples_leaf) / kwargs.smoothing).exp());
            mean.map(|m| alpha * m + (1.0 - alpha) * target_mean)
        })
        .collect();
    let mut values = values.take(&IdxCa::from_vec(PlSmallStr::EMPTY, first))?;
    values.rename("value".into());
    let encoded = Series::new("to".into(), encoded);
    Ok(StructChunked::from_series(
        "target_encoded".into(),
        values.len(),
        [&values, &encoded].into_iter(),
    )?
    .into_series())
}
