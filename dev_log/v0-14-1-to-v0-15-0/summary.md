# v0.14.1 → v0.15.0: eager-only plugin internals

The `v0.14.1-lin-reg` experiment (`v0.14.1-lin-reg-only` branch) showed how much
smaller a focused plugin could be. It prompted an audit of the full package:
internal lazy planning and streaming infrastructure were unnecessary for inputs
already collected by the host. We removed those engines, retaining the full
Python API. No plugin function fundamentally required them.

## Host versus plugin

The host is the application's Python Polars runtime. It plans lazy queries,
executes streaming queries, creates groups and schedules plugin calls. The
plugin is a separate Rust library with its own Polars dependency; it receives
Series and computes results eagerly.

**Host lazy and streaming capabilities remain available**, including PDS calls
inside grouped lazy queries. Whole-column statistics and model fitting still
materialize their inputs; host streaming does not make them bounded-memory.

## Benefits and highlights

The main benefits are a smaller binary and faster per-group calls. Avoiding
internal query planning and temporary tables matters when the host calls a
plugin thousands of times. Direct counts, Series reductions and numerical
scans also replace joins and per-group gathers where practical.

| Artifact | Matched full-package baseline | Initial eager-only build | Reduction |
| --- | ---: | ---: | ---: |
| Native library | 63,098,128 bytes | 29,510,608 bytes | 53.2% |
| Compressed wheel | 22,866,671 bytes | 10,323,515 bytes | 54.9% |

Both builds used the same release toolchain/profile and host. Feature cleanup
saved another 10,816 native bytes, reaching 29,499,648 bytes with a
10,325,093-byte wheel. The category/rank follow-up below reduces this further to
**26,232,016 native bytes** and a **9,246,441-byte wheel**: 58.4% and 59.6%
smaller than the matched full-package baseline, respectively.

Illustrative warm medians against published `polars-ds==0.14.0`, recorded during
optimization before final feature cleanup:

| Expression and workload | PyPI 0.14.0 | Optimized branch |
| --- | ---: | ---: |
| Chi-square, 100K rows / 10K categories | 18.37 ms | 5.78 ms |
| Full chi-square report, 1,000 groups × 64 rows | 2,533.90 ms | 72.99 ms |
| Eight-feature F-test, 1,000 groups × 64 rows | 2,616.15 ms | 87.10 ms |
| Binary target encoding, 1,000 groups × 64 rows | 387.70 ms | 11.00 ms |
| Kaplan–Meier, 2,000 groups × 128 rows | 885.21 ms | 43.43 ms |

These rows use process Polars/Rayon pool limits of 16, not necessarily 16 threads
inside each kernel. Runs used Python 3.10.19, Polars 2.0.0, NumPy 2.2.6, seeded
synthetic inputs and 9–15 interleaved samples. Host selection/grouped collection
is timed; imports, cold starts, peak RSS and actual Lambda execution are not.
Scheduling/frequency were uncontrolled. Results are workload-specific.

## Tradeoffs

The author originally chose DataFrames because query optimization and automatic
parallelism made them an attractive way to express statistical algorithms.
These rewrites show that specialized mathematical kernels often outperform
DataFrame implementations, even when the latter run across multiple threads.
Avoiding intermediate tables, group buffers and repeated scans can matter more
than adding parallelism. The measurements below also show where that tradeoff
does not hold.

AI assistance has been valuable in translating the mathematics into direct
kernels and exploring alternative implementations. Substantial portions of
these rewrites were AI-assisted; independent numerical references, regression
tests and paired benchmarks were used to check their correctness and value.

Multithreaded DataFrame algorithms can still win on large inputs. ROC AUC now
uses an optimized exact single-threaded kernel: bounded score counts, sort
fallback and tie-aware rank counting. Curves and combined classification
metrics share those bins; the latter computes five scalars without a curve.

One paired run with a million observations and 16 distinct score values showed:

| Process pool limit | Expression | PyPI 0.14.0 | Optimized branch |
| ---: | --- | ---: | ---: |
| 16 | Combined precision/recall/F-score/AP/AUC | 2.73 ms | 3.06 ms |
| 16 | ROC curve | 2.56 ms | 3.24 ms |
| 1 | Combined precision/recall/F-score/AP/AUC | 5.15 ms | 2.88 ms |
| 1 | ROC curve | 5.08 ms | 3.06 ms |

The ROC kernel remains sequential in both settings. Using fewer internal threads
may reduce contention when the host runs other expressions or many groups
concurrently. **That potential concurrency benefit was not measured here.**

There is no universal speedup. Earlier measurements showed million-row target
encoding, Float32 regression and some Kaplan–Meier shapes trailing PyPI. The
follow-ups below compare with the preceding branch build, not PyPI. Scheduling
and algorithm choices are guarded by workload size: small binary target groups
use direct counts; large multithreaded inputs retain native Series means. F-test adds feature parallelism only where
measurements supported it. A contiguous-slice ROC iterator experiment gave mixed
results and was rejected.

## Follow-up: host-side regression fills

Ordinary `lin_reg` now constructs predictor casts/fills as host Polars
expressions for `zero`, `one` and numeric policies. Targets and weights are not
filled. Rust retains target-row masks, prediction alignment and multi-target
null rejection; rolling/recursive wrappers are unchanged. A small Rust helper
parses the scalar once at expression construction to preserve Float32 rounding
on older Polars. Shared matrix helpers validate lengths before unchecked copies.

Paired warm medians against the preceding 0.15.0 build, with a process pool
limit of 16, three predictors plus bias, QR and 10% missing predictor values:

| Regression workload | Rust-side fill | Host-side fill |
| --- | ---: | ---: |
| Float32, 100K rows | 2.19 ms | 0.74 ms |
| Float32, 1M rows | 14.55 ms | 9.82 ms |
| Float64, 100K rows | 0.94 ms | 0.75 ms |
| Float64, 1M rows | 13.46 ms | 12.22 ms |
| Float32, 1,000 groups × 64 rows | 18.32 ms | 15.24 ms |

All 16 cases matched, covering both precisions and pool limits 16/1 with
15 interleaved samples. Tiny standalone fits were about 10–30 microseconds
slower because the host has more expression work. The existing weighted fit
with null targets still rejects a weights/sample length mismatch; this change
does not fix that separate limitation. Temporary benchmark artifacts remain
outside the repository; only these highlights are retained here.

## Follow-up: category metrics and rank correlations

Target encoding and WOE/IV share bounded exact binary category counts. Small
calls avoid group-index buffers; low-cardinality single-threaded bulk inputs
also use these counts. Large inputs with a thread pool, high cardinality and
non-binary targets retain native Series aggregation, preserving numeric
reduction behavior. Target encoding was already DataFrame-free; WOE/IV now
construct their output Struct directly too.

Numeric PSI uses a right-closed histogram with binary boundary lookup and
constructs report fields directly. Fixed bins do not require sorting all
observations as AUC does. Discrete PSI matches string category tables with a
hash map; other dtypes use Series grouping without coercing keys. Null keys on
the two sides remain separate, as in the preceding full join. NaNs, signed
zeros, large integers and categorical/enum metadata retain their key semantics.

Kendall sorts packed rank pairs and counts inversions in numeric buffers.
Xi scatters complete ordinal ranks into x order in O(n); nullable x ranks use
a Series sort to retain existing null ordering. Host Polars still computes the
ranks. Spearman already runs entirely in the host and needs no plugin change.

Paired warm medians against the preceding host-fill build, with pool limit 16:

| Expression / workload | Before | After |
| --- | ---: | ---: |
| Float64 target encoding, 1,000 groups × 64 | 77.30 ms | 10.98 ms |
| WOE, 1,000 groups × 64 | 74.23 ms | 9.35 ms |
| IV, 1,000 groups × 64 | 77.22 ms | 9.57 ms |
| Discrete PSI, 1,000 groups × 64 | 98.71 ms | 19.81 ms |
| Kendall, 1,000 groups × 64 | 41.16 ms | 6.84 ms |
| Xi, 1,000 groups × 64 | 33.25 ms | 5.88 ms |
| Custom-bin PSI, 1M rows | 23.18 ms | 8.69 ms |

All 78 cases matched numerically: 39 workloads at pool limits 1/16, with nine
interleaved samples, fixed BLAS/OpenMP limits of one and identical seeded
fixtures. Inputs covered 64, 100K and 1M rows, grouped calls and high-cardinality
categories. Grouped UInt32 target encoding was already fast and stayed near
15.55 ms at limit 16; at limit one it changed from 9.21 to 9.75 ms. Million-row
Kendall was unchanged at limit 16 (138.48 versus 138.17 ms). These tradeoffs
motivated retaining native Series aggregation for large parallel reductions.
The new native library is 11.1% smaller than the preceding 29,499,760-byte build.

The tests also exposed two existing wrapper defects. Independently evaluated,
unordered discrete-PSI value counts could misalign keys and counts; sorting by
count makes the count sequence deterministic, including ties. Both benchmark
workers use this corrected host input, so timings isolate native changes.
Target encoding now casts its prior to Float64, accepting Float32 targets.
Benchmark artifacts stay outside the repository; only highlights are retained.

## Regression null-policy workload sharing

No regression policies change in this follow-up. `skip` is the drop-row policy;
`raise` rejects null inputs, `ignore` leaves solver null handling unchanged, and
`zero`, `one` or numeric strings fill predictors in host expressions. Rust still
handles null targets and restores prediction/residual alignment. Rolling and
recursive paths also have positional `skip_window` / `FILL_WINDOW` handling;
these must preserve window and time positions rather than remove rows.

For ordinary regression, `ignore` keeps rows and performs no imputation. Matrix
conversion replaces nulls with NaNs before solving. These NaNs can contaminate
the entire fit: QR checks in both precisions returned all-NaN coefficients for
either a null predictor or a null target. This policy does not tell the solver
to exclude missing observations.

Prefer combining incoming Arrow validity bitmaps inside the plugin and copying
kept rows directly into the solver matrix. This avoids DataFrame filtering and
intermediate filtered columns. A host flag usually repeats cheap validity work
and adds an expression/plugin argument to every group. A reusable host mask may
help multiple fits on the exact same cast inputs; benchmark that case before
changing the default. A later implementation must keep targets, weights and
prediction masks aligned, and distinguish nulls from NaNs. This is a design
recommendation, not an implemented regression change.

## Feature audit and validation

DataFrames remain in entropy, integer classification metrics and some
regression/null-policy paths. This release
removes internal execution engines, not all DataFrame use.

Removed unused Rust operation features: `diff`, `array_count`, `abs`,
`cross_join`, `rank`, `log`, `cum_agg`, `round_series` and `ewma`. Explicit
`chunked_ids` was redundant through `performant`. Array dtype support is now
explicit; required numeric, categorical, struct and Object dtypes and low-level
performance options remain. Host expressions can still use all these operations.

Object support uses `polars-core/object`; `polars/object` would enable
`polars-expr`. `polars-plan` remains for plugin derive/schema support, not query
execution. The native dependency guard passes. The rebuilt extension passes **1,843
tests** normally and lazily, plus **936 minimum-Polars 1.4 checks** (three skips).
Changed Python/Rust files pass lint/format checks, and documentation builds.
Repository-wide pre-commit and `cargo fmt --check` still report existing issues
in unrelated files; their auto-format edits were restored.

The experimental `benchmarks/pds_v0.14.1_updates/internal_polars` directory was
removed; this log retains its useful measurements and conclusions.
