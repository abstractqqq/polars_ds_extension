//! Shared eager grouping primitives. The host runtime owns query execution.
use polars::prelude::*;

pub(crate) fn group_indices(frame: &DataFrame, by: &[&str]) -> PolarsResult<Vec<IdxCa>> {
    let groups = frame.group_by(by.iter().copied())?;
    Ok(groups
        .get_groups()
        .iter()
        .map(|group| {
            let indices = match group {
                GroupsIndicator::Idx((_, indices)) => indices.to_vec(),
                GroupsIndicator::Slice([first, len]) => (first..first + len).collect(),
            };
            IdxCa::from_vec(PlSmallStr::EMPTY, indices)
        })
        .collect())
}

/// Counts rows, including null keys, with the same grouping semantics as Polars.
pub(crate) fn group_counts(frame: &DataFrame, by: &[&str]) -> PolarsResult<DataFrame> {
    let groups = frame.group_by(by.iter().copied())?;
    let mut columns = groups.keys();
    let counts: Vec<IdxSize> = groups
        .get_groups()
        .iter()
        .map(|g| g.len() as IdxSize)
        .collect();
    columns.push(Series::new("cnt".into(), counts).into_column());
    DataFrame::new_infer_height(columns)
}

pub(crate) fn group_firsts(groups: &[IdxCa]) -> IdxCa {
    IdxCa::from_vec(
        PlSmallStr::EMPTY,
        groups
            .iter()
            .map(|g| {
                // Polars never creates an empty group.
                g.get(0).expect("nonempty Polars group")
            })
            .collect(),
    )
}
