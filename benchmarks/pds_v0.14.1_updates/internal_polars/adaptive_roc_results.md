# Adaptive ROC AUC: production implementation and runtime comparison

The final adaptive build removes most of the tied-score regression while
preserving distinct-score and grouped gains. All **84 cases matched both
baselines** numerically (168 complete-output comparisons). At 16 threads,
million-row tied-score scalar AUC falls from 23.875 to 3.545 ms; PyPI takes
4.032 ms in the same paired run. Combined metrics with 16 scores remain about
20% slower than PyPI at 16 threads, despite improving 5.55× over the pre-adaptive
build. At one thread, all tested cases are faster than both baselines.

## Final paired timings

Per-call medians in milliseconds; speedup is pre-adaptive / adaptive.
One million observations per row:

| Threads | Expression / score values | PyPI 0.14.0 ms | Pre-adaptive eager ms | Adaptive ms | Speedup vs eager |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | Scalar AUC / 16 | 4.032 | 23.875 | 3.545 | 6.74× |
| 16 | Scalar AUC / mostly distinct | 68.775 | 47.919 | 27.746 | 1.73× |
| 16 | Scalar AUC / 4,096 (with score transform) | 11.117 | 27.007 | 7.584 | 3.56× |
| 16 | ROC curve / 16 | 3.745 | 24.004 | 3.921 | 6.12× |
| 16 | ROC curve / mostly distinct | 70.549 | 44.821 | 44.034 | 1.02× |
| 16 | Combined metrics / 16 | 3.530 | 23.456 | 4.229 | 5.55× |
| 16 | Combined metrics / mostly distinct | 73.860 | 47.810 | 44.727 | 1.07× |
| 1 | Scalar AUC / 16 | 5.919 | 20.045 | 3.244 | 6.18× |
| 1 | Scalar AUC / mostly distinct | 106.529 | 64.969 | 27.730 | 2.34× |
| 1 | Scalar AUC / 4,096 (with score transform) | 12.358 | 31.377 | 6.457 | 4.86× |
| 1 | ROC curve / 16 | 5.878 | 19.568 | 3.594 | 5.44× |
| 1 | ROC curve / mostly distinct | 99.052 | 62.425 | 37.423 | 1.67× |
| 1 | Combined metrics / 16 | 5.945 | 20.519 | 3.605 | 5.69× |
| 1 | Combined metrics / mostly distinct | 106.875 | 65.698 | 43.883 | 1.50× |

The 16-thread distinct-score curve is effectively unchanged versus the eager
control. Its 16-score curve is about 5% slower than PyPI in this run, a small
difference relative to the uncontrolled host scheduling/frequency. The combined
16-score case is the larger remaining PyPI disadvantage. The sequential kernel
avoids query-planning and dataframe aggregation overhead, but does not reproduce
the parallel low-cardinality reduction used by the published build.

For 1,000 outer groups of 64 observations:

| Threads | Expression | PyPI 0.14.0 ms | Pre-adaptive eager ms | Adaptive ms | Speedup vs eager |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | Combined metrics / 16 | 367.473 | 121.071 | 16.059 | 7.54× |
| 16 | Scalar AUC / 16 | 314.909 | 104.306 | 4.866 | 21.44× |
| 1 | Combined metrics / 16 | 114.153 | 25.020 | 13.655 | 1.83× |
| 1 | Scalar AUC / 16 | 103.307 | 15.866 | 4.472 | 3.55× |

[All 84 timings](adaptive_roc_runtime.csv),
[16-thread raw samples](results/adaptive_roc/results-threads16.json),
[one-thread raw samples](results/adaptive_roc/results-threads1.json).

![Adaptive expression speedups against PyPI 0.14.0](results/adaptive_roc/speedups.png)

## Implementation

`src/num_ext/roc_auc.rs` implements exact score bins without Polars or dataframe
operations. `src/num_ext/tp_fp.rs` connects the kernel to scalar AUC, ROC curves,
and combined binary metrics for floating-point scores.

- At most 128 observations: sort `(Float64 score, UInt32 label)` pairs.
- Larger inputs: hash exact score bits into positive/negative counts, retaining
  at most `clamp(n / 8, 64, 4096)` distinct scores. Sort the retained bins.
- If the distinct-score limit is exceeded, discard the bounded map and sort
  the complete input. The observation that crosses the limit and the previously
  consumed prefix are included. There is no score quantization or sampled AUC.
- Validation and class counting are fused into hash/pair-buffer construction.
  Iterators traverse Series chunks directly; no forced rechunk is required.
- Signed zeros form one score bin. Adjacent Float64 values remain distinct.
  Infinite scores are supported. Computations with a positive class reject NaN
  scores and non-binary UInt32 labels with a ComputeError. Existing no-positive
  shortcuts still return undefined outputs before validating scores.

Scalar AUC accumulates the doubled Mann–Whitney numerator in `u128`. For each
ascending bin with `p` positives, `q` negatives, and `b` earlier negatives:

```text
2U += p * (2*b + q)
b  += q
AUC = 2U / (2*P*N)
```

It emits one Float64 and does not construct thresholds, a curve, or a dataframe.
Empty or single-class scalar inputs retain their NaN result. See
[the mathematical argument and alternatives](roc_auc_options.md).

ROC curves and combined metrics share the same bins and preserve ascending
thresholds, the terminal `+inf` threshold, field order, threshold inclusivity,
and existing undefined-value conventions. They construct a terminal DataFrame
for the existing metric/output interface, without dataframe grouping or sorting
on the floating-score path. Combined metrics with integer scores retain eager
integer grouping: converting those scores to Float64 before binning could merge
adjacent integers above `2**53`. The public scalar AUC and curve wrappers already
cast scores to Float64; that interface is unchanged.

The numerical kernel is sequential. Outer Polars queries retain control over
parallel/grouped execution. No dependencies or Polars features were added.
Temporary space is `O(k)` for a retained hash path and `O(n)` for pair sorting;
the pair buffer occupies 16 bytes per observation on this host. Curve outputs
also require `O(k)` space. A long tied prefix followed by new distinct scores
can force a second traversal. These thresholds are a useful starting policy,
not a guarantee of the fastest strategy for every distribution.

## Comparison method

The final paired run covers **84 workload/thread combinations**: seven ROC-related
expressions over eight profiles with 16 threads (56 cases), plus four profiles
with one thread (28 cases). The latter profiles are 64 rows, 100K rows, 1M rows,
and 1,000 groups of 64. This rerun targets the changed ROC kernels; unrelated
expressions remain covered by the full correctness suite and the
[earlier 188-case runtime matrix](eager_runtime_v014.md).

Three isolated workers run identical seeded inputs:

1. Published `polars-ds==0.14.0`, installed in a new one-time virtual environment.
2. The pre-adaptive eager wheel from `e000fd0`, labeled `eager_before_adaptive`.
3. The final adaptive wheel from this working tree, labeled `eager` in raw data.

All use CPython 3.10.19, Polars 2.0.0, NumPy 2.2.6, Linux x86-64, CPU affinity
0–15, matching Polars/Rayon limits (16 or 1), and BLAS/OpenMP limits of one.
A one-thread cap does not simulate a Lambda CPU quota. Each case is warmed twice;
nine samples interleave builds in seeded shuffled order. Equal batch counts are
calibrated to the slowest warm call, targeting 10 ms, capped at 256 calls/sample.
Timings include `select` or outer grouped `collect(engine="in-memory")`.
Construction, imports, data generation, output normalization and verification
are outside the timer. Timed workers do not run concurrently.

The seven expressions are scalar AUC with mostly distinct, 16-valued, and
4,096-valued scores; ROC curves with mostly distinct and 16-valued scores; and
combined metrics with mostly distinct and 16-valued scores. The 4,096-valued
scores are `floor(random_score * 4096) / 4096`, preserving all historical fixture
RNG draws. This explicit floor/divide expression is evaluated inside each timed
query for all three builds, so its timings include that shared transformation.
Small/grouped inputs may contain fewer than 4,096 distinct scores.
The additional operations are opt-in; the runner's original default matrix is
unchanged. Complete output comparisons use identical schemas and numeric
`rtol=1e-7, atol=1e-9`, including nested curve and combined-metric fields.

These are warm synthetic timings, not import/cold-start, peak-memory, or Lambda
measurements. Frequency and host scheduling remain uncontrolled. Small timing
differences are not universal performance guarantees. Compare paired builds
within this run; earlier absolute timings used a different host-load window.

## Validation and artifacts

- 1,669 Python tests passed against the final wheel; all 1,669 also passed through
  the lazy execution harness on Polars 2.0.0.
- 808 checks passed on minimum Polars 1.4.0, with three skips.
- Five Rust tests passed against independent quadratic pair counting, including
  exhaustive small binary labels/ties, signed zeros, infinities, adjacent floats,
  hash retention, late cardinality overflow, and invalid values on both paths.
- New public-expression tests compare scalar AUC, ROC curves, average precision,
  precision, recall and F-score against scikit-learn/independent formulas. They
  also cover Float32/Float64, misaligned Series chunks, grouped auto/in-memory/
  streaming host execution, nulls, degenerate classes, and large integer scores.
- The dependency guard confirms no native lazy, expression, or streaming engine.
- All 254 plugin exports and the Python module initializer are unchanged.
- Changed Rust files pass rustfmt; changed Python files pass repository pre-commit hooks.
- The workspace editable installation was rebuilt and its native hash matches
  the tested and benchmarked wheel exactly.

The native extension is **29,533,504 bytes**, versus 29,510,608 before adaptation:
**+22,896 bytes (0.08%)**. It remains **53.2% smaller** than unchanged main's
63,098,128-byte extension. The compressed wheel is 10,335,872 bytes. Release
settings remain Rust `nightly-2026-04-01`, optimization level 3, fat LTO, one
codegen unit, stripping, and `cp39-abi3-linux_x86_64`.

The initial adaptive implementation used a separate validation pass. Its complete
84-case results are retained in `results/adaptive_roc_initial/` as intermediate
experiment data. The final comparison below uses the fused implementation only.


Native SHA-256 values recorded by the workers:

- `pypi_014`: `7fdb2b9476eb2ce6236b67e3096d00ff5366a9807a8859fe860a3466e1e295cf`.
- `eager`: `bda73ecb93adfe06d9659774600d14f4264f3253ac435db1778ba24f62fee4a1`.
- `eager_before_adaptive`: `710f185854b8eb12c4e070ce410ec3b47dc2050eaac22ead9ffeb7f2c06f7f45`.

## Reproduction

Keep the pre-adaptive wheel installed in a separate prefix before rebuilding.
The example paths below match the local run; use equivalent separate paths if
those temporary artifacts have been removed.

```sh
uv venv --python .venv/bin/python /tmp/pds-v014-runtime
uv pip install --python /tmp/pds-v014-runtime/bin/python \
  'polars-ds==0.14.0' 'polars==2.0.0' 'numpy==2.2.6'

maturin build --release --locked --offline --interpreter .venv/bin/python \
  --out /tmp/pds-adaptive-roc-fused-wheels
uv pip install --python .venv/bin/python --no-deps \
  --target /tmp/pds-adaptive-roc-fused-installed \
  /tmp/pds-adaptive-roc-fused-wheels/polars_ds-0.14.1-cp39-abi3-linux_x86_64.whl

bench=benchmarks/pds_v0.14.1_updates/internal_polars
ops=roc_auc_distinct,roc_auc_tied,roc_auc_4096,roc_curve,roc_curve_tied,binary_metrics,binary_metrics_distinct
.venv/bin/python "$bench/compare_eager_runtime.py" \
  --old-python /tmp/pds-v014-runtime/bin/python \
  --current-python .venv/bin/python \
  --current-package /tmp/pds-adaptive-roc-fused-installed \
  --control-package /tmp/pds-eager-installed \
  --control-name eager_before_adaptive --operations "$ops" --threads 16 \
  --output "$bench/results/adaptive_roc"
.venv/bin/python "$bench/compare_eager_runtime.py" \
  --old-python /tmp/pds-v014-runtime/bin/python \
  --current-python .venv/bin/python \
  --current-package /tmp/pds-adaptive-roc-fused-installed \
  --control-package /tmp/pds-eager-installed \
  --control-name eager_before_adaptive --operations "$ops" --threads 1 \
  --profiles small,large,million,groups_1000x64 \
  --output "$bench/results/adaptive_roc"

# Requires Matplotlib in the selected interpreter.
python "$bench/plot_eager_runtime.py" "$bench/results/adaptive_roc"

# Match Maturin's PyO3 environment to reuse native dependency artifacts.
PYO3_BUILD_EXTENSION_MODULE=1 \
PYO3_ENVIRONMENT_SIGNATURE=cpython-3.10-64bit \
PYO3_PYTHON="$PWD/.venv/bin/python" \
PYTHON_SYS_EXECUTABLE="$PWD/.venv/bin/python" \
CARGO_BUILD_JOBS=2 cargo test --release --locked --offline \
  --example roc_auc_validation
```
