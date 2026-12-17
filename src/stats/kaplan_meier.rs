use polars::prelude::*;
use pyo3_polars::derive::polars_expr;

fn kaplan_meier_prob(fields: &[Field]) -> PolarsResult<Field> {
    let t = Field::new("t".into(), fields[1].dtype().clone());
    let p = Field::new("prob".into(), DataType::Float64);
    let v: Vec<Field> = vec![t, p];
    Ok(Field::new("kaplan_meier".into(), DataType::Struct(v)))
}

#[polars_expr(output_type_func=kaplan_meier_prob)]
fn pl_kaplan_meier(inputs: &[Series]) -> PolarsResult<Series> {
    let n1 = inputs[0].len();
    let n2 = inputs[1].len();

    if n1 != n2 {
        return Err(PolarsError::ShapeMismatch(
            "inputs must have the same length".into(),
        ));
    }

    if !inputs.iter().all(|s| s.dtype().is_numeric()) {
        return Err(PolarsError::ComputeError(
            "all columns must be of numeric type".into(),
        ));
    }

    // Group the duration Series directly, preserving Polars' exact numeric,
    // null, NaN and signed-zero key semantics without a DataFrame.
    let groups = inputs[1].group_tuples(true, false)?;
    let status = inputs[0].cast(&DataType::Float64)?.rechunk();
    // Null statuses count as zero events. Use one contiguous value slice so
    // gathering group events does not repeat chunk/validity lookup per row.
    let status = status.f64()?.fill_null_with_values(0.0)?;
    let status = status.cont_slice()?;
    let mut first = Vec::with_capacity(groups.len());
    let mut counts = Vec::with_capacity(groups.len());
    let mut events = Vec::with_capacity(groups.len());
    for group in groups.iter() {
        let (index, count, event_count) = match group {
            GroupsIndicator::Idx((first, indices)) => (
                first,
                indices.len(),
                indices.iter().map(|i| status[*i as usize]).sum::<f64>(),
            ),
            GroupsIndicator::Slice([first, len]) => (
                first,
                len as usize,
                (first..first + len)
                    .map(|i| status[i as usize])
                    .sum::<f64>(),
            ),
        };
        first.push(index);
        counts.push(count);
        events.push(event_count);
    }
    let first = IdxCa::from_vec(PlSmallStr::EMPTY, first);
    let times = inputs[1].take(&first)?;
    let order = times.arg_sort(SortOptions::default());
    let mut times = times.take(&order)?;
    times.rename("t".into());
    // S(t) = product over u <= t of (1 - events(u)/at_risk(u)).
    // All observations in a duration group leave the risk set together,
    // including censored observations and rows whose status is null.
    let mut at_risk = n1 as f64;
    let mut probability = 1.0;
    let probabilities: Vec<f64> = order
        .into_no_null_iter()
        .map(|i| {
            probability *= 1.0 - events[i as usize] / at_risk;
            at_risk -= counts[i as usize] as f64;
            probability
        })
        .collect();
    let probabilities = Series::new("prob".into(), probabilities);
    Ok(StructChunked::from_series(
        "kaplan_meier".into(),
        times.len(),
        [&times, &probabilities].into_iter(),
    )?
    .into_series())
}
