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

    let df = df!("status"=>&inputs[0], "time_exit"=>&inputs[1])?;
    let groups = crate::utils::eager::group_indices(&df, &["time_exit"])?;
    let first = crate::utils::eager::group_firsts(&groups);
    let times = inputs[1].take(&first)?;
    let status = inputs[0].cast(&DataType::Float64)?;
    let mut counts = Vec::with_capacity(groups.len());
    let mut events = Vec::with_capacity(groups.len());
    for group in groups {
        counts.push(group.len() as u32);
        events.push(status.take(&group)?.f64()?.sum().unwrap_or(0.0));
    }
    let table =
        df!("t" => times, "cnt" => counts, "events" => events)?.sort(["t"], Default::default())?;
    let mut at_risk = n1 as f64;
    let mut probability = 1.0;
    let probabilities: Vec<f64> = table
        .column("cnt")?
        .u32()?
        .into_no_null_iter()
        .zip(table.column("events")?.f64()?.into_no_null_iter())
        .map(|(count, events)| {
            probability *= 1.0 - events / at_risk;
            at_risk -= count as f64;
            probability
        })
        .collect();
    let table = DataFrame::new(
        table.height(),
        vec![
            table.column("t")?.clone(),
            Series::new("prob".into(), probabilities).into_column(),
        ],
    )?;

    let ca = table.into_struct("kaplan_meier".into());
    Ok(ca.into_series())
}
