//! Shared Float32/Float64 regression input preparation, without DataFrames.
use crate::linear::NullPolicy;
use crate::utils::{series_to_slice_with_extra_cap_unchecked, IndexOrder};
use num::{Float, One};
use polars::prelude::*;
use std::str::FromStr;

fn validate_lengths(inputs: &[Series]) -> PolarsResult<usize> {
    let first = inputs
        .first()
        .ok_or_else(|| PolarsError::NoData("input data is empty".into()))?;
    polars_ensure!(inputs.iter().all(|s| s.len() == first.len()), ShapeMismatch:
        "regression input columns must have equal length");
    polars_ensure!(!first.is_empty(), ComputeError: "input data is empty");
    Ok(first.len())
}

fn complete_matrix<N: PolarsNumericType>(
    inputs: &[Series],
    nrows: usize,
    add_bias: bool,
) -> PolarsResult<Vec<N::Native>>
where
    N::Native: Float,
{
    let mut data = series_to_slice_with_extra_cap_unchecked::<N>(
        inputs,
        IndexOrder::Fortran,
        if add_bias { nrows } else { 0 },
    )?;
    if add_bias {
        data.extend(std::iter::repeat(N::Native::one()).take(nrows));
    }
    Ok(data)
}

// Cast once per column, fuse null filling/filtering into the final solver copy,
// and never allocate intermediate filled/filtered Series. The mask indexes
// original rows; window policies pass no mask to retain their time positions.
fn nullable_matrix<N: PolarsNumericType>(
    inputs: &[Series],
    first_predictor: usize,
    fill: Option<N::Native>,
    mask: Option<&BooleanChunked>,
    nrows: usize,
    add_bias: bool,
    complete_selection: bool,
) -> PolarsResult<Vec<N::Native>>
where
    N::Native: Float,
{
    // Decode the row bitmap once, not once per input column. Sorted indices
    // permit gathering across independently chunked columns without rechunking.
    let selected = mask.map(|mask| {
        let mut indices = Vec::with_capacity(nrows);
        indices.extend(
            mask.downcast_iter()
                .flat_map(|chunk| chunk.values().iter())
                .enumerate()
                .filter_map(|(i, keep)| keep.then_some(i)),
        );
        indices
    });
    let mut data = Vec::with_capacity(nrows * (inputs.len() + usize::from(add_bias)));
    for (i, input) in inputs.iter().enumerate() {
        // Match the old conversion contract: fill policies cast predictors;
        // otherwise nullable inputs must already have numeric dtypes.
        polars_ensure!(input.dtype().is_numeric() || (i >= first_predictor && fill.is_some()), ComputeError: "all columns must be of numeric type");
        let column = input.cast(&N::get_static_dtype())?;
        let values = column.unpack::<N>()?;
        let missing = if i < first_predictor {
            N::Native::nan()
        } else {
            fill.unwrap_or_else(N::Native::nan)
        };
        if let Some(indices) = &selected {
            let mut offset = 0;
            let mut selected_start = 0;
            for chunk in values.downcast_iter() {
                let source = chunk.values();
                let end = offset + source.len();
                let count = indices[selected_start..].partition_point(|row| *row < end);
                let rows = &indices[selected_start..selected_start + count];
                if complete_selection || i < first_predictor || chunk.validity().is_none() {
                    // SKIP's joint mask and FILL's target mask guarantee that
                    // selected values here are valid; raw Arrow values suffice.
                    data.extend(rows.iter().map(|row| source[*row - offset]));
                } else {
                    data.extend(rows.iter().map(|row| {
                        let index = *row - offset;
                        if chunk
                            .validity()
                            .is_none_or(|validity| validity.get_bit(index))
                        {
                            source[index]
                        } else {
                            missing
                        }
                    }));
                }
                offset = end;
                selected_start += count;
            }
        } else if !values.has_nulls() {
            for chunk in values.downcast_iter() {
                data.extend_from_slice(chunk.values());
            }
        } else {
            for chunk in values.downcast_iter() {
                let source = chunk.values();
                if let Some(validity) = chunk.validity() {
                    data.extend(source.iter().copied().zip(validity.iter()).map(
                        |(value, valid)| {
                            if valid {
                                value
                            } else {
                                missing
                            }
                        },
                    ));
                } else {
                    data.extend_from_slice(source);
                }
            }
        }
    }
    if add_bias {
        data.extend(std::iter::repeat(N::Native::one()).take(nrows));
    }
    Ok(data)
}

pub(super) fn single_target<N: PolarsNumericType>(
    inputs: &[Series],
    add_bias: bool,
    policy: NullPolicy<N::Native>,
) -> PolarsResult<(Vec<N::Native>, usize, usize, BooleanChunked)>
where
    N::Native: Float + FromStr,
{
    let original_rows = validate_lengths(inputs)?;
    let nfeatures = inputs.len() - 1 + usize::from(add_bias);
    let has_null = inputs.iter().any(|s| s.has_nulls());
    if !has_null {
        polars_ensure!(original_rows >= nfeatures, ComputeError: "number of samples must be greater than or equal to number of features");
        return Ok((
            complete_matrix::<N>(inputs, original_rows, add_bias)?,
            original_rows,
            nfeatures,
            BooleanChunked::from_slice(PlSmallStr::EMPTY, &[true]),
        ));
    }
    // Python lin_reg casts/fills ordinary predictors upstream. Shared rolling,
    // recursive and other regression callers still need the fill fallback.
    let target_null = inputs[0].has_nulls();
    let mut filter = false;
    let mut fill = None;
    let mask = match policy {
        NullPolicy::RAISE => polars_bail!(ComputeError: "null values found in data"),
        NullPolicy::SKIP => {
            filter = true;
            // Only columns with nulls contribute validity bits. This combines
            // Arrow bitmaps rather than checking every field on every row.
            let mut nullable = inputs.iter().filter(|s| s.has_nulls());
            let first = nullable
                .next()
                .expect("has_null guarantees a nullable column");
            nullable.fold(first.is_not_null(), |mask, s| mask & s.is_not_null())
        }
        NullPolicy::IGNORE | NullPolicy::SKIP_WINDOW => {
            // Preserve null -> NaN and the existing sentinel convention.
            // Rolling/recursive solvers interpret this sentinel themselves.
            BooleanChunked::from_slice(PlSmallStr::EMPTY, &[false])
        }
        NullPolicy::FILL(value) | NullPolicy::FILL_WINDOW(value) => {
            fill = Some(value);
            filter = target_null && matches!(policy, NullPolicy::FILL(_));
            if filter {
                inputs[0].is_not_null()
            } else {
                BooleanChunked::from_slice(PlSmallStr::EMPTY, &[!target_null])
            }
        }
    };
    let nrows = if filter {
        mask.sum().unwrap_or(0) as usize
    } else {
        original_rows
    };
    polars_ensure!(nrows >= nfeatures, ComputeError: "number of samples must be greater than or equal to number of features");
    let data = nullable_matrix::<N>(
        inputs,
        1,
        fill,
        if filter { Some(&mask) } else { None },
        nrows,
        add_bias,
        matches!(policy, NullPolicy::SKIP),
    )?;
    Ok((data, nrows, nfeatures, mask))
}

pub(super) fn multi_target<N: PolarsNumericType>(
    inputs: &[Series],
    first_predictor: usize,
    add_bias: bool,
    policy: NullPolicy<N::Native>,
) -> PolarsResult<(Vec<N::Native>, usize, usize)>
where
    N::Native: Float + FromStr,
{
    let nrows = validate_lengths(inputs)?;
    let nfeatures = inputs.len() - first_predictor + usize::from(add_bias);
    if !inputs.iter().any(|s| s.has_nulls()) {
        return Ok((
            complete_matrix::<N>(inputs, nrows, add_bias)?,
            nrows,
            nfeatures,
        ));
    }
    // Preserve multi-target policy restrictions and target-null rejection.
    let target_null = inputs[..first_predictor].iter().any(|s| s.has_nulls());
    let fill = match policy {
        NullPolicy::RAISE => polars_bail!(ComputeError: "null values found in data"),
        NullPolicy::FILL(value) if !target_null => value,
        NullPolicy::FILL(_) => {
            polars_bail!(ComputeError: "filling nulls is not supported for multi-target linear regression when targets contain nulls")
        }
        _ => {
            polars_bail!(ComputeError: "null_policy is not supported for multi-target linear regression")
        }
    };
    Ok((
        nullable_matrix::<N>(
            inputs,
            first_predictor,
            Some(fill),
            None,
            nrows,
            add_bias,
            false,
        )?,
        nrows,
        nfeatures,
    ))
}
