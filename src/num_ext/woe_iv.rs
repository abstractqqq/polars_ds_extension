use super::category_counts::binary_category_counts;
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

// Add-one smoothing matches the original formula. No DataFrame or row-group
// buffers are needed for binary targets; non-binary sums keep Polars semantics.
fn woe_inputs(discrete: &Series, target: &Series) -> PolarsResult<(Series, Vec<f64>, Vec<usize>)> {
    polars_ensure!(discrete.len() == target.len(), ShapeMismatch: "inputs must have equal length");
    if let Some(counts) = binary_category_counts(discrete.str()?, target)? {
        return Ok((
            Series::new("value".into(), counts.values),
            counts.positives.into_iter().map(|v| v as f64).collect(),
            counts.sizes.into_iter().map(|v| v as usize).collect(),
        ));
    }
    let mask = &discrete.is_not_null() & &target.is_not_null();
    let values = discrete.filter(&mask)?;
    let target = target.filter(&mask)?;
    let groups = values.group_tuples(true, false)?;
    // SAFETY: the same filter aligns target rows with category group indices.
    let sums = unsafe { target.agg_sum(&groups) }.cast(&DataType::Float64)?;
    let mut first = Vec::with_capacity(groups.len());
    let sizes = groups
        .iter()
        .map(|g| {
            first.push(match g {
                GroupsIndicator::Idx((i, _)) => i,
                GroupsIndicator::Slice([i, _]) => i,
            });
            g.len()
        })
        .collect();
    let mut values = values.take(&IdxCa::from_vec(PlSmallStr::EMPTY, first))?;
    values.rename("value".into());
    Ok((
        values,
        sums.f64()?.iter().map(|v| v.unwrap_or(0.0)).collect(),
        sizes,
    ))
}

fn woe_result(inputs: &[Series], information_value: bool) -> PolarsResult<Series> {
    let (values, goods, sizes) = woe_inputs(&inputs[0], &inputs[1])?;
    let total_good = goods.iter().sum::<f64>();
    let total_bad = sizes.iter().sum::<usize>() as f64 - total_good;
    let metrics: Vec<f64> = goods
        .iter()
        .zip(sizes)
        .map(|(good, rows)| {
            let g = (good + 1.0) / (total_good + 2.0);
            let b = (rows as f64 - good + 1.0) / (total_bad + 2.0);
            let w = (g / b).ln();
            if information_value {
                (g - b) * w
            } else {
                w
            }
        })
        .collect();
    let (name, field) = if information_value {
        ("iv_output", "iv")
    } else {
        ("woe_output", "woe")
    };
    let metric = Series::new(field.into(), metrics);
    Ok(
        StructChunked::from_series(name.into(), values.len(), [&values, &metric].into_iter())?
            .into_series(),
    )
}

#[polars_expr(output_type_func=woe_output)]
fn pl_woe_discrete(inputs: &[Series]) -> PolarsResult<Series> {
    woe_result(inputs, false)
}

#[polars_expr(output_type_func=iv_output)]
fn pl_iv(inputs: &[Series]) -> PolarsResult<Series> {
    woe_result(inputs, true)
}
