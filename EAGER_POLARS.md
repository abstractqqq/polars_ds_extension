# Eager Rust Polars plugin audit

This branch starts from `main` at `88f7307`. It preserves the full Python API,
Python minimum, ABI baseline, package version, optional extras, and numerical
backends. Only the native plugin's internal execution architecture changes.

The host Python Polars runtime plans queries, forms groups, and schedules plugin
calls. Native plugins receive Series inputs and compute eagerly. No plugin in
the current source requires an embedded lazy or streaming execution engine.

## Replacements

| Native module | Previous internal lazy operations | Eager replacement |
| --- | --- | --- |
| `num_ext/linear_regression{,_f32}.rs` | Cast and fill predictor nulls | Series casts and fill operations |
| `num_ext/tp_fp.rs`, `num_ext/roc_auc.rs` | Group/sort thresholds, cumulative counts, metric expressions | Adaptive exact score bins and rank counting for floating scores; eager integer aggregation retained |
| `num_ext/psi.rs` | Percentage expressions and full joins | Eager join and percentage/logarithm kernels |
| `num_ext/woe_iv.rs` | Null filtering, grouped counts/sums, smoothing expressions | Eager filtering/aggregation and smoothed ratios |
| `num_ext/target_encode.rs` | Grouped means and logistic smoothing | Eager grouped means and smoothing |
| `num_ext/cond_entropy.rs` | Joint counts and marginal windows | Eager grouping and joint/marginal count reductions |
| `stats/chi2.rs` | Cartesian product, grouped counts, join and marginal windows | Eager Cartesian product/join, counts and marginal reductions |
| `stats/fstats.rs` | Grouped moments and final F-statistic expressions | Eager grouping and ANOVA reductions |
| `stats/xi_corr.rs` | Sort, adjacent differences and sums | Eager sort and numerical reductions |
| `stats/kendall_tau.rs` | Filter/sort | Eager filter/sort; existing merge-counting algorithm retained |
| `stats/kaplan_meier.rs` | Group, sort, cumulative risk and survival products | Eager groups/sort and cumulative numerical kernels |
| `utils/mod.rs` | `FieldsMapper` float-output schema helper | Equivalent direct Field/dtype mapping |

The grouping helper preserves Polars key semantics, including null categories,
and supports indexed and contiguous groups. Output schemas, grouped execution,
threshold ties, smoothing constants, null policies, and undefined metric values
are covered by regression tests. Unspecified group output order remains
unspecified; ordered reports retain their explicit sorts.

## Dependency findings

- Remove `polars/lazy`, `polars/streaming`, and `pyo3-polars/lazy`.
- Enable `dtype-struct` and `dtype-categorical` explicitly because they were
  previously available through lazy features. The full dtype tests exposed the
  implicit Categorical/Enum dependency; enabling it restores dictionary inputs.
- The umbrella `polars/object` feature also enables `polars-expr`. Preserve Object
  dtype support using a direct `polars-core` dependency with its `object` feature.
- `polars-plan` and associated support crates remain required by
  `pyo3-polars/derive` for plugin schema and FFI support. Their presence does not
  imply that a query execution engine is embedded.
- `scripts/check_eager_polars.py` checks the active normal dependency graph and
  rejects `polars-lazy`, `polars-expr`, `polars-mem-engine`, `polars-ooc`, and
  `polars-stream`. CI runs this after building the extension. `Cargo.lock` may
  retain optional engine packages; their presence in the lockfile does not mean
  they are active or compiled.

## Compatibility notes

Python expressions, pipelines, lazy queries, grouped queries, and host streaming
execution remain available. Whole-column functions still need their complete
fitting or statistical input. This migration does not make them bounded-memory
algorithms.

PSI retains the existing full-join policy: null keys do not match each other, so
null categories on both sides produce separate rows. Changing that policy would
be a separate behavioral change. Chi-square retains unobserved category pairs.

No function was found to be fundamentally dependent on lazy or streaming
execution. Some replacements implement window/cumulative formulas directly;
those require numerical and edge-case validation rather than just changing a
DataFrame method name.

## Adaptive ROC follow-up

Floating-score ROC AUC now uses exact rank counting over adaptive score bins.
ROC curves and combined binary metrics share those bins. Tiny inputs sort
pairs directly; larger inputs use a bounded hash attempt and replay the full
input through pair sorting on overflow. Integer combined metrics retain eager
integer grouping to preserve distinct values above `2**53`.
See [implementation details and new paired timings](benchmarks/pds_v0.14.1_updates/internal_polars/adaptive_roc_results.md).

## Validation and size

The following size and validation snapshot is from the initial eager migration
at `e000fd0`; the adaptive follow-up is measured separately in the linked report.

| Artifact | Unchanged main | Eager-only plugins |
| --- | ---: | ---: |
| Native extension | 63,098,128 bytes (60.18 MiB) | 29,510,608 bytes (28.14 MiB) |
| Compressed wheel | 22,866,671 bytes (21.81 MiB) | 10,323,515 bytes (9.85 MiB) |

The native extension is **53.2% smaller** with the complete API retained.
Both builds use Python 3.10.19, Rust `nightly-2026-04-01`, the unchanged release
profile (optimization level 3, fat LTO, one codegen unit, stripping), and the same
Linux x86-64 host. Local wheel tag: `cp39-abi3-linux_x86_64`.

Eager wheel SHA-256:
`d8ea49fd19db02fc58f0bca1c609632b3db8260adf38dac45c05181d7ca24214`.

Validation against the installed wheel:

- 1,639 Python tests passed, including 35 new eager-kernel contracts; the same
  1,639 tests passed through the lazy-execution test harness on Polars 2.0.0.
- The unchanged baseline passed the same 1,639 tests.
- 778 minimum-version contracts passed on Polars 1.4.0, with 3 skips.
- 129 differential cases matched the controlled baseline, including dtypes,
  reports, nulls, categorical/Enum inputs, and numerical values.
- All 254 plugin entry symbols and the Python module initializer are unchanged.
- All six Rust rcond validation tests passed.
- Documentation built successfully. Changed Python files pass pre-commit, and
  changed Rust files pass rustfmt; whitespace checks and the dependency guard pass.
- Whole-repository pre-commit/rustfmt are not clean on the starting main commit:
  the package initializer has an existing E402 lint error, and unrelated files
  have existing formatting differences. These were verified against the baseline
  and left out of this branch rather than mixing formatting changes into it.

A broader comparison against PyPI 0.14.0 and the matched main control is now
available in [the runtime report](benchmarks/pds_v0.14.1_updates/internal_polars/eager_runtime_v014.md), covering
188 workload/thread combinations, including one-thread runs and explicit
regressions. The following table is only the earlier small sanity check.

The local timing check in `benchmarks/pds_v0.14.1_updates/internal_polars/eager_plugins.py` uses 50,000 rows, two
warmups and nine timed selections. Across four alternating baseline/eager process
runs, median timings were:

| Operation | Baseline ms | Eager ms |
| --- | ---: | ---: |
| ROC AUC, distinct scores | 3.392 | 2.449 |
| Target encoding, 100 categories | 1.931 | 2.386 |
| WOE, 100 categories | 2.236 | 2.384 |
| Conditional entropy | 1.522 | 1.529 |
| F-test | 0.915 | 1.227 |

These short measurements are noisy and are not general performance guarantees.
Some eager aggregations were slower on this case; this branch establishes a
binary-size saving, not uniform speedups. Grouping shape, parallelism and removal
of optimizer-selected aggregation strategies can change runtime behavior. The initial ROC
implementation formed groups after sorting; the adaptive follow-up replaces that
path for floating scores.

Reproduce the branch's measurement and guard:

```sh
maturin build --release --locked --interpreter .venv/bin/python --out dist/eager-polars
python scripts/measure_wheel.py dist/eager-polars/polars_ds-0.14.1-cp39-abi3-linux_x86_64.whl
python scripts/check_eager_polars.py
```

The controlled baseline is built from an archive of the starting `main` commit,
using the same pinned toolchain, interpreter, target directory, release profile,
and host as this branch. This comparison keeps every package feature/API beyond
execution-engine dependencies. Local wheels are measurement artifacts, not
published distributions or validated Lambda wheels.

## Upstream API caveat

The pinned Polars release still provides public eager `GroupBy.sum`, `mean`,
and `var` methods, but marks them deprecated in favor of lazy aggregation. This
branch deliberately uses those eager methods for bulk aggregation and preserves
native sum/variance dtypes. Their removal in a future Polars upgrade would require
replacing the convenience methods with direct group reductions; it does not make
the algorithms fundamentally dependent on a lazy engine.
