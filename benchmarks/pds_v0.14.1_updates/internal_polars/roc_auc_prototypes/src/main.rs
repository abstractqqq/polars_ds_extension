//! Exact kernel-only experiments. No Polars, dataframes, serde, or unsafe code.
use foldhash::{HashMap, HashMapExt};
use std::{hint::black_box, time::Instant};

type Auc = Result<f64, &'static str>;
type Kernel = fn(&[f64], &[u32]) -> Auc;
const METHODS: [(&str, Kernel); 5] = [
    ("sort_pairs", sort_pairs),
    ("hash_bins", hash_bins),
    ("adaptive_512", adaptive),
    ("adaptive_4096", adaptive_4096),
    ("sort_minority", sort_minority),
];

fn validate(scores: &[f64], labels: &[u32]) -> Result<(u64, u64), &'static str> {
    if scores.len() != labels.len() {
        return Err("mismatched lengths");
    }
    let mut positives = 0u64;
    for (&score, &label) in scores.iter().zip(labels) {
        if score.is_nan() {
            return Err("NaN score");
        }
        if label > 1 {
            return Err("non-binary label");
        }
        positives += u64::from(label);
    }
    Ok((positives, scores.len() as u64 - positives))
}

fn finish(twice_concordant: u128, positives: u64, negatives: u64) -> f64 {
    if positives == 0 || negatives == 0 {
        f64::NAN
    } else {
        twice_concordant as f64 / (2.0 * positives as f64 * negatives as f64)
    }
}

// With ascending scores, every positive beats all preceding negatives and
// receives half credit for negatives sharing its score.
fn sorted_bins_auc(bins: &[(f64, u64, u64)], p: u64, n: u64) -> f64 {
    let mut before = 0u64;
    let mut twice_u = 0u128;
    for &(_, positives, negatives) in bins {
        twice_u += u128::from(positives) * (2 * u128::from(before) + u128::from(negatives));
        before += negatives;
    }
    finish(twice_u, p, n)
}

fn sorted_pairs_auc(scores: &[f64], labels: &[u32], p: u64, n: u64) -> f64 {
    let mut pairs: Vec<(f64, u32)> = scores.iter().copied().zip(labels.iter().copied()).collect();
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut i = 0;
    let mut before = 0u64;
    let mut twice_u = 0u128;
    while i < pairs.len() {
        let score = pairs[i].0;
        let (mut positive, mut negative) = (0u64, 0u64);
        while i < pairs.len() && pairs[i].0 == score {
            positive += u64::from(pairs[i].1);
            negative += u64::from(pairs[i].1 == 0);
            i += 1;
        }
        twice_u += u128::from(positive) * (2 * u128::from(before) + u128::from(negative));
        before += negative;
    }
    finish(twice_u, p, n)
}

fn sort_pairs(scores: &[f64], labels: &[u32]) -> Auc {
    let (p, n) = validate(scores, labels)?;
    Ok(sorted_pairs_auc(scores, labels, p, n))
}

// Both signed zero representations must share a bin; NaNs were rejected above.
fn score_key(score: f64) -> u64 {
    if score == 0.0 {
        0
    } else {
        score.to_bits()
    }
}

fn aggregate(scores: &[f64], labels: &[u32], limit: usize) -> Option<Vec<(f64, u64, u64)>> {
    let mut counts: HashMap<u64, (u64, u64)> = HashMap::with_capacity(64.min(scores.len()));
    for (&score, &label) in scores.iter().zip(labels) {
        let count = counts.entry(score_key(score)).or_insert((0, 0));
        count.0 += u64::from(label);
        count.1 += u64::from(label == 0);
        if counts.len() > limit {
            return None;
        }
    }
    let mut bins: Vec<_> = counts
        .into_iter()
        .map(|(key, (p, n))| (f64::from_bits(key), p, n))
        .collect();
    bins.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    Some(bins)
}

fn hash_bins(scores: &[f64], labels: &[u32]) -> Auc {
    let (p, n) = validate(scores, labels)?;
    let bins = aggregate(scores, labels, usize::MAX).expect("unbounded map");
    Ok(sorted_bins_auc(&bins, p, n))
}

fn adaptive(scores: &[f64], labels: &[u32]) -> Auc {
    adaptive_with_limit(scores, labels, 512)
}

fn adaptive_4096(scores: &[f64], labels: &[u32]) -> Auc {
    adaptive_with_limit(scores, labels, (scores.len() / 8).clamp(64, 4096))
}

fn adaptive_with_limit(scores: &[f64], labels: &[u32], limit: usize) -> Auc {
    let (p, n) = validate(scores, labels)?;
    if scores.len() <= 128 {
        return Ok(sorted_pairs_auc(scores, labels, p, n));
    }
    // Exact, bounded-cardinality attempt rather than a potentially misleading
    // sample. On fallback, sort the original full input, including the prefix.
    match aggregate(scores, labels, limit) {
        Some(bins) => Ok(sorted_bins_auc(&bins, p, n)),
        None => Ok(sorted_pairs_auc(scores, labels, p, n)),
    }
}

fn sort_minority(scores: &[f64], labels: &[u32]) -> Auc {
    let (p, n) = validate(scores, labels)?;
    let sorted_label = u32::from(p < n);
    let mut minority: Vec<f64> = scores
        .iter()
        .zip(labels)
        .filter_map(|(&s, &y)| (y == sorted_label).then_some(s))
        .collect();
    minority.sort_unstable_by(f64::total_cmp);
    let mut twice_u = 0u128;
    for (&score, &label) in scores.iter().zip(labels) {
        if label == sorted_label {
            continue;
        }
        let less = minority.partition_point(|s| *s < score);
        let less_equal = minority.partition_point(|s| *s <= score);
        let wins = if sorted_label == 0 {
            less
        } else {
            minority.len() - less_equal
        };
        twice_u += 2 * wins as u128 + (less_equal - less) as u128;
    }
    Ok(finish(twice_u, p, n))
}

fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn fixture(n: usize, k: usize, positive_percent: u32, late_unique: bool) -> (Vec<f64>, Vec<u32>) {
    let mut state = 68142u64;
    let mut scores = Vec::with_capacity(n);
    let mut labels = Vec::with_capacity(n);
    for i in 0..n {
        let x = next(&mut state);
        let score = if late_unique && i < n * 9 / 10 {
            0.0
        } else if k == 0 {
            (x >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
        } else {
            (x % k as u64) as f64 / k as f64
        };
        scores.push(score);
        labels.push(u32::from(
            next(&mut state) % 100 < u64::from(positive_percent),
        ));
    }
    (scores, labels)
}

fn main() {
    let scenarios = [
        ("tiny", 64, 16, 50, false),
        ("small_tied", 4096, 16, 50, false),
        ("100k_16", 100_000, 16, 50, false),
        ("100k_256", 100_000, 256, 50, false),
        ("100k_4096", 100_000, 4096, 50, false),
        ("100k_distinct", 100_000, 0, 50, false),
        ("1m_16", 1_000_000, 16, 50, false),
        ("1m_256", 1_000_000, 256, 50, false),
        ("1m_4096", 1_000_000, 4096, 50, false),
        ("1m_distinct", 1_000_000, 0, 50, false),
        ("1m_16_rare_positive", 1_000_000, 16, 1, false),
        ("1m_distinct_rare_positive", 1_000_000, 0, 1, false),
        ("1m_distinct_rare_negative", 1_000_000, 0, 99, false),
        ("1m_late_unique", 1_000_000, 0, 50, true),
    ];
    println!("scenario,rows,score_levels,positive_percent,algorithm,median_ms,min_ms,max_ms,auc");
    for (name, rows, levels, positive_percent, late) in scenarios {
        let (scores, labels) = fixture(rows, levels, positive_percent, late);
        let expected = sort_pairs(&scores, &labels).unwrap();
        let mut times: Vec<Vec<f64>> = vec![Vec::new(); METHODS.len()];
        let mut results = Vec::new();
        for (_, method) in METHODS {
            let result = method(&scores, &labels).unwrap();
            assert!(
                (result - expected).abs() < 1e-14,
                "{name}: {result} != {expected}"
            );
            results.push(result);
        }
        // Alternate method order. Black-box inputs/output prevent elimination.
        // Include per-call validation, allocation, sorting and reduction.
        for round in 0..7 {
            for offset in 0..METHODS.len() {
                let i = if round % 2 == 0 {
                    (offset + round) % METHODS.len()
                } else {
                    (METHODS.len() - 1 - offset + round) % METHODS.len()
                };
                let loops = if rows <= 64 {
                    4096
                } else if rows <= 4096 {
                    32
                } else {
                    1
                };
                let start = Instant::now();
                for _ in 0..loops {
                    black_box(METHODS[i].1(black_box(&scores), black_box(&labels)).unwrap());
                }
                times[i].push(start.elapsed().as_secs_f64() * 1000.0 / loops as f64);
            }
        }
        for (i, (method, _)) in METHODS.iter().enumerate() {
            times[i].sort_unstable_by(f64::total_cmp);
            println!(
                "{name},{rows},{levels},{positive_percent},{method},{:.6},{:.6},{:.6},{:.16}",
                times[i][3], times[i][0], times[i][6], results[i]
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn brute(scores: &[f64], labels: &[u32]) -> f64 {
        let (p, n) = validate(scores, labels).unwrap();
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
        finish(twice_u, p, n)
    }
    fn check(scores: &[f64], labels: &[u32]) {
        let expected = brute(scores, labels);
        for (name, method) in METHODS {
            let result = method(scores, labels).unwrap();
            assert!(
                result == expected || (result.is_nan() && expected.is_nan()),
                "{name}: {result} != {expected}"
            );
        }
    }
    #[test]
    fn exhaustive_binary_labels_and_tied_scores() {
        for n in 0..=7 {
            for pattern in 0..(1u32 << n) {
                let labels: Vec<_> = (0..n).map(|i| (pattern >> i) & 1).collect();
                for k in [1, 2, 3, 8] {
                    let (scores, _) = fixture(n as usize, k, 50, false);
                    check(&scores, &labels);
                }
            }
        }
    }
    #[test]
    fn zeros_infinities_and_degenerate_classes() {
        check(
            &[-0.0, 0.0, f64::INFINITY, f64::NEG_INFINITY, 0.0],
            &[0, 1, 0, 1, 0],
        );
        check(&[1.0, 2.0], &[0, 0]);
        check(&[1.0, 2.0], &[1, 1]);
        check(&[1.0], &[1]);
        check(&[], &[]);
    }
    #[test]
    fn known_auc_values() {
        let cases: &[(&[f64], &[u32], f64)] = &[
            (&[0.1, 0.4, 0.35, 0.8], &[0, 0, 1, 1], 0.75),
            (&[1.0, 1.0, 1.0, 1.0], &[0, 1, 0, 1], 0.5),
            (&[0.1, 0.9], &[0, 1], 1.0),
            (&[0.1, 0.9], &[1, 0], 0.0),
            (
                &[f64::NEG_INFINITY, -0.0, 0.0, f64::INFINITY],
                &[0, 1, 0, 1],
                0.875,
            ),
        ];
        for (scores, labels, expected) in cases {
            for (name, method) in METHODS {
                assert_eq!(method(scores, labels).unwrap(), *expected, "{name}");
            }
        }
    }

    #[test]
    fn invalid_inputs_are_errors() {
        for (_, method) in METHODS {
            assert!(method(&[f64::NAN], &[0]).is_err());
            assert!(method(&[1.0], &[2]).is_err());
            assert!(method(&[1.0], &[]).is_err());
        }
    }
    #[test]
    fn adaptive_fallback_cannot_drop_a_prefix_or_merge_close_scores() {
        let (mut scores, labels) = fixture(1500, 0, 50, true);
        scores[1498] = 0.5;
        scores[1499] = f64::from_bits(0.5f64.to_bits() + 1);
        check(&scores, &labels);
        // The late 1,000 distinct scores exceed both adaptive limits after a long tie prefix.
        let (mut scores, labels) = fixture(6000, 0, 50, false);
        scores[..5000].fill(0.0);
        check(&scores, &labels);
    }
}
