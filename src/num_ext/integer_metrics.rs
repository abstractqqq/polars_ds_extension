//! Exact adaptive integer-score bins; never cast score keys to Float64.
use super::roc_auc::{BinaryMetrics, Counts, MetricsAccumulator};
use foldhash::{HashMap, HashMapExt};
use std::hash::Hash;

// The public threshold is Float64. Compare integers against its mathematical
// ceiling, handling infinities and the i128 endpoints before converting.
// This avoids rounding adjacent large integer scores into the same threshold.
enum Cutoff {
    All,
    None,
    AtLeast(i128),
}
impl Cutoff {
    fn new(threshold: f64) -> Result<Self, &'static str> {
        if threshold.is_nan() {
            return Err("classification threshold must not be NaN");
        }
        if threshold <= i128::MIN as f64 {
            Ok(Self::All)
        } else if threshold >= -(i128::MIN as f64) {
            Ok(Self::None)
        } else {
            Ok(Self::AtLeast(threshold.ceil() as i128))
        }
    }
    fn includes(&self, score: i128) -> bool {
        match self {
            Self::All => true,
            Self::None => false,
            Self::AtLeast(min) => score >= *min,
        }
    }
}

fn for_each_bin<S, F, I, V>(len: usize, rows: F, mut visit: V) -> Result<Counts, &'static str>
where
    S: Copy + Ord + Hash,
    F: Fn() -> I,
    I: Iterator<Item = (S, u32)>,
    V: FnMut(Counts, S, Counts),
{
    if len > 128 {
        let limit = (len / 8).clamp(64, 4096);
        let mut bins: HashMap<S, Counts> = HashMap::with_capacity(64);
        let mut totals = Counts {
            positives: 0,
            negatives: 0,
        };
        let mut overflow = false;
        for (score, label) in rows() {
            totals.record_label(label)?;
            let bin = bins.entry(score).or_insert(Counts {
                positives: 0,
                negatives: 0,
            });
            bin.positives += u64::from(label);
            bin.negatives += u64::from(label == 0);
            if bins.len() > limit {
                overflow = true;
                break;
            }
        }
        if !overflow {
            let totals = totals.check_len(len)?;
            let mut bins: Vec<_> = bins.into_iter().collect();
            bins.sort_unstable_by_key(|(score, _)| *score);
            for (score, counts) in bins {
                visit(totals, score, counts);
            }
            return Ok(totals);
        }
        // Drop the bounded map, then replay all rows, including its prefix.
    }
    let mut totals = Counts {
        positives: 0,
        negatives: 0,
    };
    let mut pairs = Vec::with_capacity(len);
    for (score, label) in rows() {
        totals.record_label(label)?;
        pairs.push((score, label));
    }
    let totals = totals.check_len(len)?;
    pairs.sort_unstable_by_key(|(score, _)| *score);
    let mut i = 0;
    while i < pairs.len() {
        let score = pairs[i].0;
        let mut bin = Counts {
            positives: 0,
            negatives: 0,
        };
        while i < pairs.len() && pairs[i].0 == score {
            bin.positives += u64::from(pairs[i].1);
            bin.negatives += u64::from(pairs[i].1 == 0);
            i += 1;
        }
        visit(totals, score, bin);
    }
    Ok(totals)
}

pub(super) fn binary_metrics<S, F, I>(
    len: usize,
    rows: F,
    threshold: f64,
) -> Result<BinaryMetrics, &'static str>
where
    S: Copy + Ord + Hash + Into<i128>,
    F: Fn() -> I,
    I: Iterator<Item = (S, u32)>,
{
    let cutoff = Cutoff::new(threshold)?;
    let mut accumulator = MetricsAccumulator::default();
    let counts = for_each_bin(len, rows, |totals, score, bin| {
        accumulator.record(
            totals,
            bin.positives,
            bin.negatives,
            cutoff.includes(score.into()),
        );
    })?;
    Ok(accumulator.finish(counts))
}
