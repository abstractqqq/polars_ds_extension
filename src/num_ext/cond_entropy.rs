use foldhash::{HashMap, HashMapExt};
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;

// Series grouping supplies exact dense IDs without coercing category dtypes.
// Nulls, NaNs and signed zeros retain Polars' grouping semantics.
fn category_ids(values: &Series) -> PolarsResult<(Vec<usize>, usize)> {
    let groups = values.group_tuples(values.len() > 4096, false)?;
    let mut ids = vec![0; values.len()];
    for (id, group) in groups.iter().enumerate() {
        match group {
            GroupsIndicator::Idx((_, indices)) => {
                for i in indices.iter() {
                    ids[*i as usize] = id;
                }
            }
            GroupsIndicator::Slice([first, len]) => {
                ids[first as usize..(first + len) as usize].fill(id);
            }
        }
    }
    Ok((ids, groups.len()))
}

// String categories can be counted in one pass without allocating row IDs.
// Bound the joint cardinality; replay the complete input via native category
// grouping on overflow. None is an ordinary category on both axes.
fn string_entropy(x: &StringChunked, y: &StringChunked) -> Option<f64> {
    let mut groups: HashMap<Option<&str>, (u64, HashMap<Option<&str>, u64>)> =
        HashMap::with_capacity(16);
    let mut distinct = 0;
    for (x, y) in x.iter().zip(y.iter()) {
        let (marginal, joint) = groups
            .entry(y)
            .or_insert_with(|| (0, HashMap::with_capacity(4)));
        *marginal += 1;
        let count = joint.entry(x).or_insert(0);
        if *count == 0 {
            distinct += 1;
        }
        *count += 1;
        if distinct > 4096 {
            return None;
        }
    }
    let total = x.len() as f64;
    Some(
        -groups
            .into_values()
            .map(|(marginal, counts)| {
                counts
                    .into_values()
                    .map(|n| {
                        let n = n as f64;
                        (n / total) * (n / marginal as f64).ln()
                    })
                    .sum::<f64>()
            })
            .sum::<f64>(),
    )
}

#[polars_expr(output_type=Float64)]
fn pl_conditional_entropy(inputs: &[Series]) -> PolarsResult<Series> {
    polars_ensure!(inputs[0].len() == inputs[1].len(), ShapeMismatch: "inputs must have equal length");
    if let (Ok(x), Ok(y)) = (inputs[0].str(), inputs[1].str()) {
        if let Some(entropy) = string_entropy(x, y) {
            return Ok(Series::new("H(x|y)".into(), [entropy]));
        }
    }
    let (x, _) = category_ids(&inputs[0])?;
    let (y, ny) = category_ids(&inputs[1])?;
    let mut marginal = vec![0u64; ny];
    let mut joint: HashMap<(usize, usize), u64> = HashMap::with_capacity(x.len().min(4096));
    for (x, y) in x.into_iter().zip(y) {
        marginal[y] += 1;
        *joint.entry((x, y)).or_insert(0) += 1;
    }
    // H(X|Y) = -sum_xy (n_xy/N) ln(n_xy/n_y). Direct conditional
    // probabilities avoid subtracting two nearly equal entropy estimates.
    // For empty inputs the reduction is empty and returns the historical zero.
    let total = inputs[0].len() as f64;
    let entropy = -joint
        .into_iter()
        .map(|((_, y), n)| {
            let n = n as f64;
            (n / total) * (n / marginal[y] as f64).ln()
        })
        .sum::<f64>();
    Ok(Series::new("H(x|y)".into(), [entropy]))
}
