//! Exact adaptive binary-score reductions, independent of Polars and dataframes.
use foldhash::{HashMap, HashMapExt};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Counts {
    pub(crate) positives: u64,
    pub(crate) negatives: u64,
}

impl Counts {
    pub(crate) fn len(self) -> usize {
        (self.positives + self.negatives) as usize
    }

    fn record(&mut self, score: f64, label: u32) -> Result<(), &'static str> {
        if score.is_nan() {
            return Err("roc auc: prediction scores must not contain NaN");
        }
        if label > 1 {
            return Err("roc auc: actual labels must be binary (0 or 1)");
        }
        self.positives += u64::from(label);
        self.negatives += u64::from(label == 0);
        Ok(())
    }

    fn check_len(self, expected_len: usize) -> Result<Self, &'static str> {
        if self.len() != expected_len {
            return Err("roc auc: inputs must have equal length");
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Bin {
    pub(crate) score: f64,
    pub(crate) positives: u64,
    pub(crate) negatives: u64,
}

// Validation and class counting are fused into bin construction. The callback
// receives final class totals before any bin, without an extra full input pass.
// A fresh iterator replays the entire input on fallback, including its prefix.
pub(crate) fn for_each_bin<F, I, V>(
    len: usize,
    rows: F,
    mut visit: V,
) -> Result<Counts, &'static str>
where
    F: Fn() -> I,
    I: Iterator<Item = (f64, u32)>,
    V: FnMut(Counts, Bin),
{
    if len > 128 {
        let limit = (len / 8).clamp(64, 4096);
        let mut counts: HashMap<u64, (u64, u64)> = HashMap::with_capacity(64);
        let mut overflow = false;
        let mut totals = Counts {
            positives: 0,
            negatives: 0,
        };
        for (score, label) in rows() {
            totals.record(score, label)?;
            // Signed zero denotes one score; never quantize neighboring floats.
            let key = if score == 0.0 { 0 } else { score.to_bits() };
            let count = counts.entry(key).or_insert((0, 0));
            count.0 += u64::from(label);
            count.1 += u64::from(label == 0);
            if counts.len() > limit {
                overflow = true;
                break;
            }
        }
        if !overflow {
            let totals = totals.check_len(len)?;
            let mut bins: Vec<Bin> = counts
                .into_iter()
                .map(|(key, (positives, negatives))| Bin {
                    score: f64::from_bits(key),
                    positives,
                    negatives,
                })
                .collect();
            bins.sort_unstable_by(|a, b| a.score.total_cmp(&b.score));
            for bin in bins {
                visit(totals, bin);
            }
            return Ok(totals);
        }
        // Drop the bounded map before allocating the pair-sort buffer.
    }
    let mut totals = Counts {
        positives: 0,
        negatives: 0,
    };
    let mut pairs = Vec::with_capacity(len);
    for (score, label) in rows() {
        totals.record(score, label)?;
        pairs.push((score, label));
    }
    let totals = totals.check_len(len)?;
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut i = 0;
    while i < pairs.len() {
        let mut bin = Bin {
            score: pairs[i].0,
            positives: 0,
            negatives: 0,
        };
        while i < pairs.len() && pairs[i].0 == bin.score {
            bin.positives += u64::from(pairs[i].1);
            bin.negatives += u64::from(pairs[i].1 == 0);
            i += 1;
        }
        visit(totals, bin);
    }
    Ok(totals)
}

pub(crate) fn auc<F, I>(len: usize, rows: F) -> Result<f64, &'static str>
where
    F: Fn() -> I,
    I: Iterator<Item = (f64, u32)>,
{
    // Tie-aware Mann–Whitney U: each positive wins against lower-scored
    // negatives and earns half a win against negatives in its own score bin.
    // Accumulate twice U exactly; convert only for the final normalization.
    let mut negatives_before = 0u64;
    let mut twice_u = 0u128;
    let counts = for_each_bin(len, rows, |_, bin| {
        twice_u += u128::from(bin.positives)
            * (2 * u128::from(negatives_before) + u128::from(bin.negatives));
        negatives_before += bin.negatives;
    })?;
    Ok(twice_u as f64 / (2.0 * counts.positives as f64 * counts.negatives as f64))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check(scores: &[f64], labels: &[u32]) {
        let rows = || scores.iter().copied().zip(labels.iter().copied());
        let mut bins = Vec::new();
        let counts = for_each_bin(scores.len(), rows, |_, b| bins.push(b)).unwrap();
        let mut twice_u = 0u128;
        for (&positive, &label) in scores.iter().zip(labels) {
            if label != 1 {
                continue;
            }
            for (&negative, &other) in scores.iter().zip(labels) {
                if other == 0 {
                    twice_u += if positive > negative {
                        2
                    } else {
                        u128::from(positive == negative)
                    };
                }
            }
        }
        let expected = twice_u as f64 / (2.0 * counts.positives as f64 * counts.negatives as f64);
        let actual = auc(scores.len(), rows).unwrap();
        assert!(actual == expected || actual.is_nan() && expected.is_nan());
        assert_eq!(
            bins.iter().map(|b| b.positives).sum::<u64>(),
            counts.positives
        );
        assert_eq!(
            bins.iter().map(|b| b.negatives).sum::<u64>(),
            counts.negatives
        );
        assert!(bins.windows(2).all(|b| b[0].score < b[1].score));
    }
    #[test]
    fn exhaustive_ties_and_degenerate_classes() {
        for n in 0..=7 {
            for pattern in 0..1u32 << n {
                let labels: Vec<_> = (0..n).map(|i| pattern >> i & 1).collect();
                for k in [1, 2, 3, 8] {
                    let scores: Vec<_> = (0..n).map(|i| ((i * 7 + 3) % k) as f64).collect();
                    check(&scores, &labels);
                }
            }
        }
    }
    #[test]
    fn signed_zeros_infinities_and_adjacent_scores() {
        check(
            &[f64::NEG_INFINITY, -0.0, 0.0, f64::INFINITY],
            &[0, 1, 0, 1],
        );
        check(&[0.5, f64::from_bits(0.5f64.to_bits() + 1)], &[0, 1]);
    }
    #[test]
    fn late_cardinality_overflow_replays_the_prefix() {
        let mut scores = vec![0.0; 6000];
        for (i, value) in scores[5000..].iter_mut().enumerate() {
            *value = i as f64 + 1.0;
        }
        let labels: Vec<_> = (0..6000).map(|i| (i % 3 == 0) as u32).collect();
        check(&scores, &labels);
    }
    #[test]
    fn hash_path_preserves_tie_counts() {
        let scores: Vec<_> = (0..8192).map(|i| (i % 16) as f64).collect();
        let labels: Vec<_> = (0..8192).map(|i| (i % 3 == 0) as u32).collect();
        check(&scores, &labels);
    }
    #[test]
    fn invalid_inputs_are_rejected() {
        assert!(auc(1, || [(f64::NAN, 0)].into_iter()).is_err());
        assert!(auc(1, || [(0.0, 2)].into_iter()).is_err());
        assert!(auc(2, || [(0.0, 1)].into_iter()).is_err());
        for distinct in [false, true] {
            let rows = || (0..8192).map(|i| (if distinct { i as f64 } else { 0.5 }, 0));
            assert!(auc(8193, || rows().chain([(f64::NAN, 1)])).is_err());
            assert!(auc(8193, || rows().chain([(0.5, 2)])).is_err());
        }
    }
}
