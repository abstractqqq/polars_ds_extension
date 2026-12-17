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
10,325,093-byte wheel. The subsequent kernel follow-ups reduce this further to
**24,635,216 native bytes** and a **8,809,306-byte wheel**: 61.0% and 61.5%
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
That follow-up produced a 26,232,016-byte native library, 11.1% smaller than
the preceding 29,499,760-byte build.

The tests also exposed two existing wrapper defects. Independently evaluated,
unordered discrete-PSI value counts could misalign keys and counts; sorting by
count makes the count sequence deterministic, including ties. Both benchmark
workers use this corrected host input, so timings isolate native changes.
Target encoding now casts its prior to Float64, accepting Float32 targets.
Benchmark artifacts stay outside the repository; only highlights are retained.

## Follow-up: shared regression preparation and conditional entropy

Float32 and Float64 regression now share DataFrame-free input preparation.
`skip` combines only the nullable columns' Arrow validity bitmaps, decodes the
retained row indices once, and gathers each column directly into the final
column-major solver matrix. The original row mask restores prediction/residual
alignment. Independently chunked and sliced inputs require no rechunking.
A first implementation decoded the mask separately per column and was replaced
after benchmarks showed substantial bulk overhead.

`ignore` retains rows and maps nulls to NaNs during the matrix copy; it does not
impute or exclude missing observations. Those NaNs can contaminate the entire
fit. `raise` rejects nulls before allocating the matrix. Host-side predictor
fills remain in ordinary `lin_reg`; the shared native helpers still support
other callers' fill policies, target-null filtering and multi-target rejection.
Rolling/recursive policies retain their original row positions and sentinel
conventions. All 48 baseline comparison cases for those callers matched.
Existing weighted fits that reject a post-filter weights/sample mismatch still
do so. `skip` treats NaNs as values, preserving its null-only filtering contract.

A separate host mask remains unnecessary for a single fit. Reuse across several
fits on exactly the same cast inputs is a possible future optimization.
Removing DataFrames also permits nullable predictors with the same expression
name, such as `x` and `x**2`; preparation uses column positions.

Conditional entropy counts joint categories and marginals directly and reduces
`-sum_xy (n_xy/N) * ln(n_xy/n_y)`. String inputs use bounded one-pass counts;
over 4,096 joint categories, the full input is replayed through generic Series
category IDs. Other dtypes use that generic path directly. Nulls remain
categories, NaNs and signed zeros retain native equality, and large integers,
categoricals, enums and list keys are not coerced. Small Series grouping stays
single-threaded to avoid per-group scheduling overhead.

Paired warm medians against commit `14e9a19`, pool limit 16, 1,000 groups × 64
rows. Regression uses two predictors plus bias, QR, 10% predictor nulls and 5%
target nulls:

| Expression / policy | Before | After |
| --- | ---: | ---: |
| Float64 regression, skip | 59.45 ms | 12.34 ms |
| Float32 regression, skip | 72.05 ms | 13.75 ms |
| Float64 regression, zero fill | 50.56 ms | 10.87 ms |
| Conditional entropy, integer categories | 95.06 ms | 8.00 ms |
| Conditional entropy, string categories | 145.52 ms | 6.17 ms |

All 48 benchmark cases matched: 24 workloads at pool limits 1/16, nine
interleaved samples, with BLAS/OpenMP limits of one. Bulk results remain mixed.
At limit 16, million-row Float64 skip was unchanged (13.32 vs 13.27 ms), while
Float32 skip slowed from 8.43 to 11.05 ms. At limit one, Float64 skip improved
from 13.24 to 11.93 ms and Float32 changed from 10.54 to 11.53 ms. The direct
filtered copy uses a temporary retained-index vector and less internal
parallelism; removing DataFrames does not guarantee a bulk speedup. Million-row
string entropy improved from 18.08 to 16.55 ms at limit 16. Only highlights are
retained here; temporary benchmark artifacts remain outside the repository.

The resulting native library is 26,104,176 bytes and the wheel is 9,196,280
bytes. The integer-score `query_binary_metrics` DataFrame fallback is unchanged.

## Experiment: host-side skip filtering and CSE

Coefficient-only, unweighted fits were compared with the preceding DataFrame
build (`14e9a19`) and the current direct Rust preparation. The host experiment
builds one `all_horizontal(is_not_null(...))` predicate from the target and
actual predictor expressions, then filters every input with that predicate.
A second variant also casts predictors to the solver dtype after filtering.
This experiment initially left the production wrapper unchanged; the adoption
below follows the author’s preference for host-side filtering.

Optimized Polars 2.0.0 plans hoist the predicate into one `WITH_COLUMNS`
`__POLARS_CSER_*` temporary and reuse it in all filtered plugin arguments.
This also happens before grouped aggregation for the tested row-wise
expressions. Disabling common-subexpression elimination repeats the predicate.
CSE avoids repeated predicate evaluation, but adds a materialized mask column
and a plan stage; timings with CSE disabled were sometimes similar or faster.

Warm medians for two predictors plus bias, QR, 10% predictor nulls and 5% target
nulls. Host filter+cast uses normal lazy optimization, including CSE:

| Pool limit / workload | Earlier DataFrame prep | Current Rust prep | Host filter+cast |
| --- | ---: | ---: | ---: |
| 16 / Float32, 1M rows | 7.69 ms | 10.26 ms | 8.02 ms |
| 1 / Float32, 1M rows | 8.31 ms | 9.02 ms | 6.35 ms |
| 16 / Float64, 1M rows | 9.48 ms | 9.06 ms | 9.73 ms |
| 1 / Float64, 1M rows | 9.39 ms | 8.04 ms | 8.80 ms |
| 16 / Float32, 1,000 groups × 64 | 57.77 ms | 11.81 ms | 11.23 ms |
| 16 / Float32, 1,000 groups × 512 | 63.55 ms | 20.22 ms | 16.40 ms |

For million-row Float32 at limit 16, host filtering without predictor casts was
8.49 ms; with casts it was 8.02 ms, or 8.20 ms with CSE disabled. At limit one,
those times were 8.12, 6.35 and 6.81 ms. Moving filtering and post-filter dtype
conversion to the host matters more here than mask reuse alone.

This is not a universal improvement. At limit one, 100K rows with eight
Float64 predictors took 1.30 ms with direct Rust preparation versus 1.94 ms
with host filter+cast. Row-wise derived expressions and null-free controls also
showed regressions in some configurations. Small grouped fits were mostly close.
The measurements show workload-dependent tradeoffs. The adoption below
prioritizes host-side ownership and consistent behavior across both precisions.

All 40 workloads matched across the compared strategies, including both
precisions, pool limits 1/16, 2/8 predictors, derived expressions, null-free
controls, grouped lazy calls and eager selections. Each strategy also matched
NumPy least squares for the whole fit or the first group. Runs used eleven
randomized interleaved samples with equal loops, BLAS/OpenMP limits of one,
and identical seeds, Python/Polars/NumPy versions and solver settings.
Fixture/query construction and imports were excluded; query execution was
included. CPU frequency and scheduling were uncontrolled. Eager selections did
not explicitly enable CSE; the plan evidence above concerns optimized lazy
queries. Prediction alignment, weighted fits and window semantics were outside
this experiment. Scripts, complete timings and plans remain in `/tmp`; only
these highlights are retained in the repository.

## Adoption: host-side skip for Float32 and Float64

Ordinary single-target `lin_reg(..., null_policy="skip")` now uses host filtering
for both precisions, regardless of workload size. One shared predicate covers
the actual predictor expressions, target and supplied weights. Every input is
filtered with that predicate and cast to the solver dtype afterward. Optimized
lazy plans share the predicate through CSE; eager execution still uses the same
expressions without promising CSE. Rust receives prepared, non-null columns.

Prediction/residual output is restored in the host using retained-row indices
from the predicate's cumulative sum. Dropped rows retain valid Struct values
whose two fields are null, matching the previous output contract. Restoration
works in select, with_columns, grouped aggregation and over expressions,
including rank-gated fits. NaNs are still retained by skip.

Weights now undergo the same filtering as the target and predictors, fixing
the previous weighted-skip weights/sample mismatch. Null weights also exclude
their rows. Fill policies retain their existing behavior, including the separate
weighted-fill/null-target limitation. Multi-target restrictions and rolling,
recursive, report, quantile and logistic callers are unchanged; the shared
DataFrame-free Rust fallback remains available for them.

The native library remains 26,104,176 bytes. The updated Python wrapper produces
a 9,196,854-byte wheel. New tests compare both precisions with NumPy weighted
and unweighted least squares, including nullable/sliced/chunked inputs, groups,
all execution engines, output alignment, struct validity and window mapping.

## PCA/SVD: remove redundant Rust filtering

`pca` and `singular_values` already filter complete rows in host expressions
before centering. Rust now validates the prepared columns and copies them
directly into the Float64 solver buffer. It performs no second null filter and
constructs no DataFrame. The cheap null/dtype/shape checks remain; NaNs are not
silently removed. `principal_components` retains its existing null rejection.

Removed the DataFrame-only feature renaming and unused `to_frame`, grouping,
and Column-to-buffer helpers. The integer-score `query_binary_metrics`
fallback is now the only remaining DataFrame construction in plugin code;
that implementation is unchanged.

All 12 paired PCA/SVD runtime cases matched, covering 64 and 100K rows and
1,000 groups × 64 at pool limits 1/16, with nine interleaved samples and
BLAS/OpenMP limits of one. Results were small or mixed: grouped PCA at limit
one changed from 16.43 to 15.33 ms; grouped singular values at limit 16 changed
from 15.72 to 15.14 ms. Bulk singular values at limit 16 changed from 1.63 to
1.70 ms. Removing redundant container work does not imply a universal speedup.
New tests independently compare singular values and PCA covariance
reconstruction with NumPy across nulls, Float32/Float64, centering, duplicate
expression names, sliced/chunked inputs, grouped calls and execution engines.

The native library is now 26,085,376 bytes and the wheel is 9,185,926 bytes.
Only benchmark highlights are retained here; detailed artifacts remain in `/tmp`.

## Integer combined metrics: remove the final DataFrame path

`query_binary_metrics` now counts positives and negatives per exact integer
score, sorts score bins and reduces them directly to precision, recall,
F-score, average precision and ROC AUC. Repeated scores use a bounded hash map;
high-cardinality inputs replay through a sorted pair buffer. The metric
accumulator is shared with floating-score metrics, with tie-aware integer
Mann–Whitney counts for AUC and a step-function AP reduction.

Integer keys retain their original width and exact ordering. Thresholds remain
Float64 API values, but comparisons use their mathematical ceiling against
integer keys, with explicit infinity and Int128-boundary handling. This fixes
a pre-existing cutoff error from converting bin keys to Float64: for scores
`2**53 + [0,1,2,3]`, labels `[0,1,0,1]` and threshold `float(2**53)`, precision
is now correctly 1/2 rather than 2/3. AP and AUC retain distinct adjacent keys.
Invalid binary labels and NaN thresholds now receive explicit errors on this
path. The historical no-positive shortcut and undefined-result conventions
remain intact.

There is now no DataFrame construction in plugin source. No additional Polars
features or dependencies were enabled. At this stage the native library was
**24,638,816 bytes**, 1,446,560 bytes smaller than the preceding build; the
wheel was **8,810,327 bytes**.

Paired warm medians against the preceding PCA-cleanup build, pool limit 16:

| Integer metrics workload | DataFrame path | Direct bins |
| --- | ---: | ---: |
| Int64, 1M rows / 16 scores | 19.96 ms | 3.18 ms |
| Int64, 100K rows / 100K possible scores | 7.18 ms | 2.76 ms |
| Int64, 1,000 groups × 64 | 105.16 ms | 13.48 ms |
| Int64, 1,000 groups × 512 | 185.28 ms | 17.26 ms |
| UInt64 above 2**63, 100K rows / 16 scores | 2.08 ms | 0.36 ms |
| Int128 above 2**100, 100K rows / 16 scores | 2.69 ms | 0.46 ms |

All 22 cases matched, covering pool limits 1/16 and eleven randomized,
interleaved samples with equal loops and BLAS/OpenMP limits of one. Imports,
fixture construction and cold starts were excluded. One workload regressed:
a 100K-row input with late cardinality overflow took 0.65 versus 0.44 ms at
limit one. Replaying its long prefix adds work; at limit 16 that case improved
from 0.87 to 0.70 ms. CPU scheduling and frequency were uncontrolled. Only
highlights remain in the repository; detailed artifacts stay in `/tmp`.

New tests cover enabled signed/unsigned dtypes, ties, chunks/slices, grouping,
large exact keys, Int128 endpoints, fractional/infinite/NaN thresholds,
cardinality fallback and degenerate classes. Results are checked with
scikit-learn for ordinary scores and independent exact-integer references for
large scores. Nine Int128 cases skip on Polars 1.4, which predates that dtype.

## Feature audit and validation

No plugin implementation constructs a DataFrame. Shared regression preparation,
conditional entropy, PCA/SVD and integer-score combined metrics now use host
expressions, Series operations or direct kernels. Unused DataFrame utilities
have been removed. Low-level Series grouping remains where it preserves key
semantics or performs better; host lazy/grouped/streaming queries still work.

Removed unused Rust operation features: `diff`, `array_count`, `abs`,
`cross_join`, `rank`, `log`, `cum_agg`, `round_series` and `ewma`. Explicit
`chunked_ids` was redundant through `performant`. Array dtype support is now
explicit; required numeric, categorical, struct and Object dtypes and low-level
performance options remain. Host expressions can still use all these operations.

Object support uses `polars-core/object`; `polars/object` would enable
`polars-expr`. `polars-plan` remains for plugin derive/schema support, not query
execution. The native guard now rejects both execution-engine dependencies and
DataFrame code in `src/`; it passes. No further plugin DataFrame rewrite remains.

The minimum supported Python is now 3.10 and the extension uses `abi3-py310`.
CI covers every Python minor from 3.10 through 3.15; release builds and package
metadata use the same floor. Test dependency markers retain older compatible
SciPy/scikit-learn releases on Python 3.10 while allowing releases with newer
interpreter wheels on Python 3.13–3.15.
`scikit-survival`, used only as an external Kaplan–Meier reference, is omitted
on Python 3.15 because upstream currently supports through 3.14; those reference
comparisons skip there while the package's independent survival tests still run.

The rebuilt extension passes **2,041
tests** normally and lazily on Python 3.10, plus **1,128 minimum-Polars 1.4
checks** on Python 3.10 (12 skips,
including nine Int128 availability skips).
Changed Python/Rust files pass lint/format checks, and documentation builds.
Repository-wide pre-commit and `cargo fmt --check` still report existing issues
in unrelated files; their auto-format edits were restored.

The experimental `benchmarks/pds_v0.14.1_updates/internal_polars` directory was
removed; this log retains its useful measurements and conclusions.
