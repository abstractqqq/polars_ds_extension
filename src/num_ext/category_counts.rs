//! Shared exact binary reductions for string-category encoders.
use foldhash::{HashMap, HashMapExt};
use polars::prelude::*;
use pyo3_polars::export::polars_core::runtime::RAYON as POOL;

pub(super) struct CategoryCounts<'a> {
    pub(super) values: Vec<&'a str>,
    pub(super) positives: Vec<u64>,
    pub(super) sizes: Vec<u64>,
}

// Null pairs are omitted. A non-binary target requests the caller's native
// numeric aggregation fallback, preserving dtype-specific sum/mean behavior.
fn count<'a, I>(values: &'a StringChunked, labels: I) -> Option<CategoryCounts<'a>>
where
    I: Iterator<Item = Option<Option<bool>>>,
{
    let limit = (values.len() / 8).clamp(64, 4096);
    let mut counts: HashMap<&str, (u64, u64)> = HashMap::with_capacity(values.len().min(256));
    for (key, label) in values.iter().zip(labels) {
        if let (Some(key), Some(label)) = (key, label) {
            let positive = label?;
            let entry = counts.entry(key).or_insert((0, 0));
            entry.0 += u64::from(positive);
            entry.1 += 1;
            if counts.len() > limit {
                return None;
            }
        }
    }
    let mut out = CategoryCounts {
        values: Vec::with_capacity(counts.len()),
        positives: Vec::with_capacity(counts.len()),
        sizes: Vec::with_capacity(counts.len()),
    };
    for (key, (positive, size)) in counts {
        out.values.push(key);
        out.positives.push(positive);
        out.sizes.push(size);
    }
    Some(out)
}

pub(super) fn binary_category_counts<'a>(
    values: &'a StringChunked,
    target: &Series,
) -> PolarsResult<Option<CategoryCounts<'a>>> {
    polars_ensure!(values.len() == target.len(), ShapeMismatch: "inputs must have equal length");
    // Bulk native Series reductions win when a thread pool is available;
    // small per-group calls and single-threaded low-cardinality inputs use
    // direct counts. Both paths avoid DataFrames and execution engines.
    if target.len() > 4096 && POOL.current_num_threads() > 1 {
        return Ok(None);
    }
    macro_rules! numeric {
        ($accessor:ident) => {
            count(
                values,
                target.$accessor()?.iter().map(|v| {
                    v.map(|v| {
                        if v == 0 as $accessor {
                            Some(false)
                        } else if v == 1 as $accessor {
                            Some(true)
                        } else {
                            None
                        }
                    })
                }),
            )
        };
    }
    Ok(match target.dtype() {
        DataType::Boolean => count(values, target.bool()?.iter().map(|v| v.map(Some))),
        DataType::UInt32 => numeric!(u32),
        DataType::UInt64 => numeric!(u64),
        DataType::Int32 => numeric!(i32),
        DataType::Int64 => numeric!(i64),
        DataType::Float32 => numeric!(f32),
        DataType::Float64 => numeric!(f64),
        // Smaller integers preserve their values through an Int32 cast.
        DataType::UInt8 | DataType::UInt16 | DataType::Int8 | DataType::Int16 => {
            let cast = target.cast(&DataType::Int32)?;
            count(
                values,
                cast.i32()?.iter().map(|v| {
                    v.map(|v| match v {
                        0 => Some(false),
                        1 => Some(true),
                        _ => None,
                    })
                }),
            )
        }
        _ => None,
    })
}
