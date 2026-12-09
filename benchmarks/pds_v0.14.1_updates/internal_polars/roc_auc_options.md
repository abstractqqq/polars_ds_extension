# Salvaging ROC AUC without an internal query engine

## Production follow-up

The bounded adaptive candidate is now implemented in `src/num_ext/roc_auc.rs`
and integrated through `tp_fp.rs`. See [the end-to-end follow-up](adaptive_roc_results.md)
for production validation and whole-expression timings. The measurements below
remain the original standalone prototype experiment.

## Recommendation

Give scalar ROC AUC a dedicated exact rank-counting kernel, rather than deriving
it by materializing a generic ROC/precision table. Start with a bounded adaptive
choice between direct pair sorting and score hashing. Keep an aggregate-first
eager path as the smaller, lower-risk change if a dedicated kernel is deferred.

For the curve and combined metrics, share sorted score bins and compute their
outputs directly. Avoid rebuilding a DataFrame just to discard most of its
columns. No approach below needs a lazy or streaming execution engine.

The standalone implementations and measurements below are research prototypes. Their timings are
kernel-only and **must not be compared directly** with the Python/plugin timings
in [the previous runtime report](eager_runtime_v014.md): the fixture generator,
call boundary, threading, and work performed differ.

## Why the pre-adaptive eager path regressed

The pre-adaptive `src/num_ext/tp_fp.rs::tp_fp_frame` sorted all `n` observations, then grouped them.
With one million rows and only 16 score values, the previous implementation
aggregated first and sorted only 16 rows. In the end-to-end benchmark the pre-adaptive
scalar ROC AUC took 24.473 ms versus 3.797 ms for PyPI 0.14.0; combined binary
metrics showed the same regression. Distinct-score and small-group cases benefit
from that order, so simply swapping to one fixed strategy is insufficient.

That scalar `pl_roc_auc` also constructed thresholds, TPR, FPR, and precision, drops
unused columns, and integrates a curve. None of those output arrays is necessary
to return one scalar AUC.

## Exact tie-aware formulation

For binary, unweighted labels, let `P` and `N` be the class totals. For every
ascending score bin let `p` and `q` be its positive and negative counts, and `b`
the number of negatives at strictly lower scores. Then:

```text
2U += p * (2*b + q)
b  += q
AUC = 2U / (2*P*N)
```

Each positive-negative pair contributes one win when the positive score is
higher, half a win when tied, and zero otherwise. This is the normalized,
tie-aware Mann–Whitney interpretation of AUC; see the
[mlr3 measure documentation](https://mlr3.mlr-org.com/reference/mlr_measures_classif.auc.html).
The official [scikit-learn ROC AUC API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)
is a useful external validation target when integrating the kernel.

The prototypes accumulate the doubled numerator in `u128`, with `u64` class
counts, and convert to Float64 at the final division. This avoids allocating
rank arrays or rounding each pair contribution.

## Approaches

| Approach | Time | Temporary space | Role |
| --- | --- | --- | --- |
| Eager aggregate first, sort groups | Expected `O(n + k log k)` | `O(n+k)` including eager grouping indices | Small production patch for tied-score cases; still uses a DataFrame |
| Sort `(score, label)` pairs, scan ties | `O(n log n)` | `O(n)`; pair buffer is 16 bytes/row on this host | Simple exact scalar baseline; good for high cardinality and tiny groups |
| Hash exact scores into `(positive, negative)` counts, sort bins | Expected `O(n + k log k)` | `O(k)` | Strong candidate for repeated scores |
| Bounded hash attempt, fallback to pair sorting | Expected `O(n + k log k)` when retained; `O(n log n)` on fallback | Bounded map, or pair-sort buffer | Recommended starting point for mixed workloads |
| Sort only the smaller class and binary-search opposite-class scores | `O(n + m log m + (n-m) log(m+1))` | `O(m)`, where `m=min(P,N)` | Memory-oriented alternative for imbalanced classes; not a general CPU winner here |

All four dataframe-free approach families are implemented in
`roc_auc_prototypes/src/main.rs`. The two adaptive variants use a fixed cap of
512, or `clamp(n/8, 64, 4096)` respectively. Inputs of at most 128 rows use direct
pair sorting. These constants are experiment parameters, not tuned production
thresholds.

The hash key uses exact Float64 bits, canonicalizing both signed zeros to one
key and rejecting NaNs. Neighboring floating-point values remain separate. This
is **not quantization**. The adaptive path stops when its exact distinct-score
count exceeds the limit and then sorts the complete original input, including
the consumed prefix. It never estimates AUC from a sample.

## Measured kernel results

Single-threaded, generic release Rust on the same host; one million rows per
row below. Per-call validation, allocation, sorting/hashing, and reduction are
included. Data generation is excluded. Each algorithm is warmed once, then seven
samples alternate/rotate method order. Tiny cases batch multiple calls and use
`black_box`; large cases use one call/sample. CSV reports median/min/max.
The isolated crate uses the pinned toolchain, optimization level 3, fat LTO,
one codegen unit, and only the already-used `foldhash` dependency.

| Input | Sort pairs ms | Hash bins ms | Adaptive 512 ms | Adaptive 4096 ms | Minority sort ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 scores, balanced classes | 8.297 | 3.357 | 3.026 | 3.125 | 26.447 |
| 4,096 scores, balanced classes | 13.897 | 4.011 | 13.578 | 3.946 | 41.607 |
| Mostly distinct, balanced classes | 28.427 | 73.959 | 28.677 | 28.476 | 45.451 |
| Mostly distinct, ~1% positives | 28.373 | 73.688 | 28.613 | 27.922 | 27.104 |
| 90% equal-score prefix, then mostly distinct | 7.773 | 7.032 | 9.596 | 9.489 | 26.513 |

The bounded 4096/density variant retains the hashing benefit for 4,096 repeated
scores and falls back close to the pair-sort baseline for mostly distinct
scores. Always hashing is substantially worse on distinct inputs. A cap of 512
misses the useful 4,096-score regime.

The late-unique fixture deliberately shows an adaptive weakness: after scanning
a long constant prefix, a fallback must revisit the full input. This costs an
extra pass and is slower than either preferred fixed method on that fixture.
No one cap or path is established as optimal for every input. Minority sorting
used much less temporary storage on the 1% minority case, but its CPU advantage
there is small; it was much slower for balanced classes.

[All 70 kernel timing rows](results/roc_auc_kernel_timings.csv) cover 64, 4,096,
100K and 1M rows, multiple cardinalities, imbalance in both directions, and the
nonstationary prefix case.

## Further dataframe-free options

- **Sorted indices instead of pairs:** retain the original Series buffers and
  sort row indices. This can halve the principal buffer to about 8 bytes/row,
  but indirect comparisons/gathers can hurt cache locality. Not benchmarked here.
- **Exact dense histograms:** useful for a genuinely bounded integer score
  domain. Do not silently round arbitrary probabilities into bins: that changes
  ties and therefore AUC. The current Python wrapper casts scores to Float64;
  preserving integer dtypes would require an explicit interface decision.
- **Parallel local maps and merging:** large low-cardinality inputs can use
  per-thread counts, merge them, then sort only `k` bins. Keep small/per-group
  calls sequential and respect the plugin caller context to avoid nested pools.
- **Sample for algorithm selection, never for the AUC value:** sampling positions
  across the input may avoid a misleading constant prefix. A bad choice affects
  speed only; the selected exact method must still process all observations.
- **Compress the consumed prefix on fallback:** instead of re-expanding a huge
  tied prefix, retain weighted `(score,p,q)` bins and append unprocessed rows as
  singleton bins. Sort and merge all equal scores before reducing. This remains
  exact, but needs a memory/cost gate because weighted records can be larger.
  This variant is an unbenchmarked follow-up, not a claimed improvement.

## Original integration plan

1. Extract a scalar `auc_from_series` helper and use chunk-aware numeric iterators
   so grouped slices and multi-chunk input remain valid. Avoid a forced rechunk
   solely for AUC; allocate a buffer only for the selected method.
2. Use the tiny-sort/bounded-map/full-sort strategy as a candidate. Fuse class
   counting and validation with input traversal where practical; the prototypes
   use a common validation pass for clarity.
3. Add a shared sorted-score-bin representation for combined binary metrics and
   ROC curves. A descending scan can accumulate AUC and average precision and
   determine precision/recall at the requested threshold. Emit Series only for
   fields the public API actually returns. Preserve the current threshold,
   infinity-padding, field-order, and undefined-value conventions.
4. Test against scikit-learn and independent pairwise counts, including ties,
   signed zeros, adjacent floats, infinities, all-one-class inputs, empty/null
   inputs, invalid labels, grouped and multi-chunk execution. The prototype
   rejects NaNs/non-binary labels and returns NaN for empty/single-class inputs;
   those are not automatically the desired public validation changes.
5. Re-run the relocated full-expression matrix against the fixed pre-change
   binary, PyPI 0.14.0, and the new candidate. Kernel-only numbers do not establish
   that the end-to-end plugin regression has been fixed.

## Validation and reproduction

Five Rust tests cover exhaustive small binary label patterns with ties, known
AUC values, signed zeros/infinities, degenerate classes, invalid inputs, adjacent
floats, and fallback after a long tied prefix. All pass against an independent
quadratic positive/negative pair counter. Every timed algorithm also agrees
with the pair-sort reference on its benchmark fixture.

```sh
cargo test --release --locked --manifest-path \
  benchmarks/pds_v0.14.1_updates/internal_polars/roc_auc_prototypes/Cargo.toml
cargo run --release --locked --manifest-path \
  benchmarks/pds_v0.14.1_updates/internal_polars/roc_auc_prototypes/Cargo.toml \
  > benchmarks/pds_v0.14.1_updates/internal_polars/results/roc_auc_kernel_timings.csv
```

The experimental crate is isolated with its own workspace and lockfile, is marked
`publish = false`, contains no unsafe code, and is not a production dependency.
