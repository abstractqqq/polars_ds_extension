# Runtime comparison: PyPI 0.14.0 vs eager plugins

Measured on 2026-12-08. The eager migration substantially improves small inputs
and repeated per-group calls. It is **not a uniform speedup**: large inputs with
few distinct classification scores, high-cardinality Kaplan–Meier, and some
chi-square/F-test shapes regress. The smaller native binary and eager architecture
can be retained while those particular kernels are improved.

## Scope and validity

- 20 affected expressions, eight input shapes, 136 cases with 16 threads.
- An additional 52 cases with one thread: 64 rows, 100K rows, and 1,000 × 64 groups.
- Three builds per case: **PyPI `polars-ds==0.14.0`**, the verified freshly built
  eager branch at `e000fd0`, and unchanged `main` at `88f7307` built locally with
  the same toolchain/profile as the eager branch.
- Same CPython 3.10.19, Polars 2.0.0, NumPy 2.2.6, Linux x86-64, and CPU affinity
  0–15. Both Polars and Rayon thread limits are 16 or 1; BLAS/OpenMP limits are 1.
  A one-thread cap is not a CPU-quota or AWS Lambda simulation.
- Fixed seeded inputs; frame generation, expression construction, imports, IPC,
  output normalization and verification are outside the timer. Timings include
  `DataFrame.select` or the outer lazy grouped query's `collect`.
- Each case warms each build twice, then takes nine interleaved timing samples
  in seeded shuffled build order. Every build uses the same loop count per
  sample, calibrated to the slowest warm call (target 10 ms; 1–256 calls/sample).
  Values below are per-call medians. No timed workers run concurrently.
- Complete outputs are compared after canonicalizing unspecified report order.
  Float tolerances are `rtol=1e-7, atol=1e-9`; f32 regression uses `2e-5` for both.
  **184 cases passed against both baselines. Four grouped PSI cases failed
  equivalence and are excluded from speedup claims.** All 188 cases executed.
- This measures warm execution, not import latency, cold starts, or memory.
  Host scheduling and CPU frequency are uncontrolled; small differences should
  not be treated as universal guarantees. Cases are synthetic and equally
  weighted below, not an estimate of application-wide speedup.

The extra locally built main control matters: PyPI may use different compiler
flags or dependency revisions. The major gains and regressions also occur
against that control; its timings are retained in the CSV and raw samples.

## Results by shape

Speedup is old median / eager median: above 1 is faster. “Faster” and “slower”
counts use a practical 20% threshold, not a statistical significance test.
Medians summarize the tested expressions within each shape, not weighted usage.

| Threads | Profile | Validated cases | ≥20% faster | ≥20% slower | Median speedup |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | small | 20 | 19 | 0 | 1.87× |
| 16 | medium | 20 | 18 | 0 | 1.68× |
| 16 | large | 20 | 9 | 5 | 1.13× |
| 16 | million | 20 | 5 | 5 | 1.00× |
| 16 | high_cardinality | 20 | 3 | 5 | 1.05× |
| 16 | groups_64x64 | 11 | 10 | 0 | 2.39× |
| 16 | groups_1000x64 | 11 | 11 | 0 | 5.21× |
| 16 | groups_2000x128 | 11 | 11 | 0 | 6.19× |
| 1 | small | 20 | 20 | 0 | 3.60× |
| 1 | large | 20 | 6 | 2 | 1.12× |
| 1 | groups_1000x64 | 11 | 11 | 0 | 4.86× |

Profiles: `small` = 64 rows/4 categories; `medium` = 4,096/32;
`large` = 100,000/100; `million` = 1,000,000/100; `high_cardinality` =
100,000/10,000. Grouped profiles are groups × rows/group, with eight inner
categories. Distinct scores are uniform random; tied scores have 16 values.
Regression uses three predictors plus bias, with 10% nulls in one predictor,
`null_policy="zero"`, and QR. The F-test covers one and eight features.

## Representative 16-thread timings

All times are milliseconds, including the outer grouped query where applicable.

| Workload | PyPI 0.14.0 ms | Eager ms | Change |
| --- | ---: | ---: | --- |
| 64 rows: confusion metrics | 3.933 | 0.643 | 6.12× faster |
| 1,000 × 64: null-filled regression f64 | 122.263 | 13.922 | 8.78× faster |
| 2,000 × 128: WOE | 2237.160 | 203.995 | 10.97× faster |
| 2,000 × 128: conditional entropy | 1885.521 | 214.109 | 8.81× faster |
| 2,000 × 128: target encoding | 1583.546 | 226.099 | 7.00× faster |
| 1M rows, 16 score values: ROC AUC | 3.797 | 24.473 | 6.45× slower |
| 1M rows, 16 score values: binary metrics | 3.263 | 21.981 | 6.74× slower |
| 100K rows, many event times: Kaplan–Meier | 3.551 | 7.337 | 2.07× slower |
| 100K rows, 10K categories: chi-square | 19.285 | 32.459 | 1.68× slower |
| 100K rows, 10K categories: eight-feature F-test | 4.853 | 9.373 | 1.93× slower |
| 1M rows, 100 categories: eight-feature F-test | 34.654 | 17.510 | 1.98× faster |

The same effect remains with one thread. For 1,000 groups of 64 rows:

| Expression | PyPI 0.14.0 ms | Eager ms | Change |
| --- | ---: | ---: | --- |
| Confusion metrics | 401.733 | 35.681 | 11.26× faster |
| ROC AUC, tied scores | 99.875 | 15.048 | 6.64× faster |
| Target encoding | 100.780 | 17.051 | 5.91× faster |
| Conditional entropy | 83.277 | 17.146 | 4.86× faster |
| Null-filled regression f64 | 39.783 | 12.165 | 3.27× faster |

## Interpretation and follow-up targets

The results support the planning-overhead hypothesis **for small inputs and
many-group execution**: the old implementation constructs and executes an
internal query for each plugin invocation; the eager implementation avoids those
subqueries. The matched local main baseline corroborates this interpretation.
Removing compiled features alone would not establish a runtime improvement.

The regressions are workload-specific and do not establish that eager execution
is intrinsically slower. Code inspection suggests the following causes; these
are inferences, not a profiler-based attribution:

1. **Large tied classification scores:** the eager path sorts all input rows
   before grouping, whereas the previous path aggregates scores first and sorts
   the much smaller threshold table. The new strategy helps distinct-score and
   small-group cases but loses on million-row/16-score inputs. An adaptive or
   aggregate-first eager path is the first optimization target.
2. **Kaplan–Meier with many event times:** the eager implementation takes a Series
   for each group to sum events. Bulk eager grouped aggregation could avoid those
   allocations and preserve the binary-size benefit.
3. **High-cardinality chi-square and some F-tests:** direct group traversal,
   temporary gathers, per-feature passes, and different parallelism can lose
   optimizer-selected bulk aggregation advantages. F-test direction changes with
   data size; the million-row/eight-feature case improves while the 100K/10K-class
   case regresses. These need shape-specific tuning rather than a general claim.

Production kernels were held fixed throughout this comparison.

## Pre-existing grouped PSI issue

The grouped PSI wrapper obtains category and count fields from separate
`value_counts()` expression evaluations. Unspecified value-count order can pair
categories with the wrong counts in grouped execution. This is present in both
PyPI 0.14.0 and current main/eager builds; it is not evidence of a new eager
numerical regression.

A two-group fixture of 64 rows per group used actual counts `{a:40,b:20,c:4}`
and baseline counts `{a:8,b:16,c:40}`. All 12 unmodified PyPI runs had incorrect
pairings in that check. Forcing `value_counts(sort=True)` **only in the temporary
reproduction process** gave 0/12 incorrect results. No production fix is included
in this benchmark task. The four grouped PSI timings remain available for
inspection, but their CSV speedup cells and chart cells are marked invalid.

## Artifacts and reproduction

- [All 188 median timings and validation statuses](eager_runtime_v014.csv).
- [Heatmap](results/speedups.png); generated by
  `plot_eager_runtime.py` using Matplotlib.
- Raw nine-sample timings, metadata and native hashes:
  `benchmarks/pds_v0.14.1_updates/internal_polars/results/results-threads16.json` and `results-threads1.json`.
- Captured complete outputs: `benchmarks/pds_v0.14.1_updates/internal_polars/results/outputs/*.arrow`.
- Runner: `benchmarks/pds_v0.14.1_updates/internal_polars/compare_eager_runtime.py`.

The benchmark creates a throwaway environment for the published package:

```sh
uv venv --python .venv/bin/python /tmp/pds-v014-runtime
uv pip install --python /tmp/pds-v014-runtime/bin/python \
  'polars-ds==0.14.0' 'polars==2.0.0' 'numpy==2.2.6'
```

The actual run loaded the already-built eager wheel from
`/tmp/pds-eager-installed`, whose native SHA-256 exactly matches
`target/release/lib_polars_ds.so`. The checkout's editable package still loaded
the older 60 MiB source-tree `.so` and reported 0.14.0, so it was deliberately
not used as the eager worker. Build verification prevents an old-vs-old comparison.

```sh
.venv/bin/python benchmarks/pds_v0.14.1_updates/internal_polars/compare_eager_runtime.py \
  --old-python /tmp/pds-v014-runtime/bin/python \
  --current-package /tmp/pds-eager-installed \
  --control-package /tmp/pds-eager-baseline-installed \
  --threads 16 --samples 9 --sample-ms 10 --output benchmarks/pds_v0.14.1_updates/internal_polars/results

.venv/bin/python benchmarks/pds_v0.14.1_updates/internal_polars/compare_eager_runtime.py \
  --old-python /tmp/pds-v014-runtime/bin/python \
  --current-package /tmp/pds-eager-installed \
  --control-package /tmp/pds-eager-baseline-installed \
  --profiles small,large,groups_1000x64 \
  --threads 1 --samples 9 --sample-ms 10 --output benchmarks/pds_v0.14.1_updates/internal_polars/results
```

The `--current-package`/`--control-package` paths are isolated wheel installations
using `uv pip install --no-deps --target ... wheel.whl`; the control is optional
if only a PyPI comparison is wanted. See `EAGER_POLARS.md` for the controlled
baseline build. For the plot, install Matplotlib in an appropriate temporary
environment and run:

```sh
python benchmarks/pds_v0.14.1_updates/internal_polars/plot_eager_runtime.py benchmarks/pds_v0.14.1_updates/internal_polars/results
```

Native binary identities for this run:

| Build | Native SHA-256 |
| --- | --- |
| pypi_014 | `7fdb2b9476eb2ce6236b67e3096d00ff5366a9807a8859fe860a3466e1e295cf` |
| eager | `710f185854b8eb12c4e070ce410ec3b47dc2050eaac22ead9ffeb7f2c06f7f45` |
| main_control | `14a4518087dec3563467892588d8e37b1b9e5e959ea4d8f8eaa04900aa0c1b0c` |
