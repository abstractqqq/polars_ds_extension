//! Shared Float32/Float64 regression input preparation, without DataFrames.
use super::linear_regression::LRKwargs;
use crate::linear::NullPolicy;
use crate::utils::{series_to_slice_with_extra_cap_unchecked, IndexOrder};
use faer::{Mat, MatRef};
use faer_traits::RealField;
use num::{Float, One};
use polars::prelude::*;
use polars_core::runtime::RAYON as POOL;
use polars_core::utils::rayon::prelude::{IntoParallelIterator, ParallelIterator};
use pyo3_polars::export::polars_arrow::{array::ListArray, offset::OffsetsBuffer};
use std::ops::Range;
use std::str::FromStr;

/// The columns of all groups, one after another. Group `i` is rows `offsets[i]..offsets[i + 1]`.
pub(super) struct Groups {
    columns: Vec<Series>,
    offsets: OffsetsBuffer<i64>,
}

/// `lin_reg` packs each column into one list per fit, so that Polars calls the plugin once for
/// all groups instead of once per group. Separate columns are a single fit and give None.
pub(super) fn packed_groups(inputs: &[Series]) -> PolarsResult<Option<Groups>> {
    if inputs.is_empty() || !inputs.iter().all(|s| s.dtype().is_list()) {
        return Ok(None);
    }
    let mut columns = Vec::with_capacity(inputs.len());
    let mut offsets = Vec::with_capacity(inputs.len());
    for s in inputs {
        let s = s.rechunk();
        let s = s.trim_lists_to_normalized_offsets().unwrap_or(s);
        columns.push(s.list()?.get_inner().rechunk());
        offsets.push(s.list()?.offsets()?);
    }
    polars_ensure!(offsets.iter().all(|o| *o == offsets[0]), ShapeMismatch: "regression input columns must have equal length");
    let offsets = offsets.swap_remove(0);
    Ok(Some(Groups { columns, offsets }))
}

/// Fits every group in parallel and returns one list per group: predictions and residuals if
/// `pred`, otherwise coefficients. Without nulls, `solve` reads the columns as plain slices.
/// `fit` handles nulls, but is slower because it creates several Polars objects per group.
pub(super) fn fit_groups<N>(
    groups: &Groups,
    kwargs: &LRKwargs,
    pred: bool,
    solve: impl Fn(
            MatRef<N::Native>,
            MatRef<N::Native>,
            Option<&[N::Native]>,
            &LRKwargs,
        ) -> PolarsResult<Option<Mat<N::Native>>>
        + Sync,
    fit: impl Fn(&[Series], &LRKwargs) -> PolarsResult<Series> + Sync,
) -> PolarsResult<Series>
where
    N: PolarsNumericType,
    N::Native: Float + RealField,
{
    // Without nulls the policy is not used, but a misspelled one must still raise
    NullPolicy::<f64>::try_from(kwargs.null_policy.as_ref())
        .map_err(|e| PolarsError::ComputeError(e.into()))?;
    let Groups { columns, offsets } = groups;
    let slices = columns.iter().map(|s| match s.len() {
        0 => Ok(&[][..]), // an empty column may have no chunk to read
        _ => s.unpack::<N>()?.cont_slice(),
    });
    match slices.collect::<PolarsResult<Vec<_>>>() {
        Ok(slices) => in_parallel(offsets.len_proxy(), |run| {
            fit_slices::<N>(&slices, offsets, run, kwargs, pred, &solve)
        }),
        Err(_) => in_parallel(offsets.len_proxy(), |run| {
            let fit_group = |i| -> PolarsResult<Series> {
                let (start, end) = offsets.start_end(i);
                let group = columns.iter().map(|c| c.slice(start as i64, end - start));
                let out = fit(&group.collect::<Vec<_>>(), kwargs)?;
                Ok(if pred {
                    out.implode()?.into_series()
                } else {
                    out
                })
            };
            // There are nulls, so there are groups, and every run has at least one
            let mut out = fit_group(run.start)?;
            for i in run.skip(1) {
                out.append(&fit_group(i)?)?;
            }
            Ok(out.rechunk())
        }),
    }
}

/// Calls `fit` on runs of consecutive groups in parallel and joins the results in order.
fn in_parallel(
    n_groups: usize,
    fit: impl Fn(Range<usize>) -> PolarsResult<Series> + Sync,
) -> PolarsResult<Series> {
    let size = n_groups.div_ceil(POOL.current_num_threads() * 16).max(1);
    let starts: Vec<usize> = (0..n_groups.max(1)).step_by(size).collect();
    let parts: Vec<Series> = POOL.install(|| {
        starts
            .into_par_iter()
            .map(|start| fit(start..(start + size).min(n_groups)))
            .collect::<PolarsResult<_>>()
    })?;
    let mut out = parts[0].clone();
    for part in &parts[1..] {
        out.append(part)?;
    }
    Ok(out)
}

/// Fits a run of groups without nulls. A singular group has null coefficients or predictions.
fn fit_slices<N>(
    columns: &[&[N::Native]],
    offsets: &OffsetsBuffer<i64>,
    run: Range<usize>,
    kwargs: &LRKwargs,
    pred: bool,
    solve: impl Fn(
        MatRef<N::Native>,
        MatRef<N::Native>,
        Option<&[N::Native]>,
        &LRKwargs,
    ) -> PolarsResult<Option<Mat<N::Native>>>,
) -> PolarsResult<Series>
where
    N: PolarsNumericType,
    N::Native: Float + RealField,
{
    let (weights, columns) = columns.split_at(kwargs.weighted as usize);
    let nfeats = columns.len() - 1 + kwargs.bias as usize;
    let rows = (offsets.as_slice()[run.end] - offsets.as_slice()[run.start]) as usize;
    let builder = |name: &str, size| {
        ListPrimitiveChunkedBuilder::<N>::new(name.into(), run.len(), size, N::get_static_dtype())
    };
    let mut coeffs = builder("coeffs", if pred { 0 } else { run.len() * nfeats });
    let mut fitted = builder("pred", if pred { rows } else { 0 });
    let mut resid = builder("resid", if pred { rows } else { 0 });
    let mut data = Vec::new();
    for i in run.clone() {
        let (start, end) = offsets.start_end(i);
        let n = end - start;
        polars_ensure!(n > 0, ComputeError: "input data is empty");
        polars_ensure!(n >= nfeats, ComputeError: "number of samples must be greater than or equal to number of features");
        data.clear();
        for column in columns {
            data.extend_from_slice(&column[start..end]);
        }
        if kwargs.bias {
            data.resize(data.len() + n, N::Native::one());
        }
        let y = MatRef::from_column_major_slice(&data[..n], n, 1);
        let x = MatRef::from_column_major_slice(&data[n..], n, nfeats);
        let beta = solve(x, y, weights.first().map(|w| &w[start..end]), kwargs)?;
        match (beta, pred) {
            (Some(beta), false) => coeffs.append_slice(beta.col_as_slice(0)),
            (None, false) => coeffs.append_null(),
            (Some(beta), true) => {
                let y_hat = x * &beta;
                fitted.append_slice(y_hat.col_as_slice(0));
                resid.append_slice((y - &y_hat).col_as_slice(0));
            }
            (None, true) => {
                fitted.append_iter(std::iter::repeat_n(None, n));
                resid.append_iter(std::iter::repeat_n(None, n));
            }
        }
    }
    if !pred {
        return Ok(coeffs.finish().into_series());
    }
    // Two lists per group become one list of structs
    let fitted = fitted.finish();
    let columns = [
        fitted.get_inner().with_name("pred".into()),
        resid.finish().get_inner().with_name("resid".into()),
    ];
    let values = StructChunked::from_series(PlSmallStr::EMPTY, columns[0].len(), columns.iter())?;
    let values = values.into_series().chunks()[0].clone();
    let dtype = ListArray::<i64>::default_datatype(values.dtype().clone());
    let lists = ListArray::<i64>::new(dtype, fitted.offsets()?, values, None);
    Ok(ListChunked::with_chunk(PlSmallStr::EMPTY, lists).into_series())
}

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
