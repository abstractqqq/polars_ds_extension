# Normal and optimized Faer paths

Run from the repository root, using the root build cache:

```sh
CARGO_TARGET_DIR=target cargo bench --offline \
  --manifest-path crates/argmin/Cargo.toml --features legacy --bench compare_paths \
  > /tmp/argmin-paths.csv
```

Short smoke run or selected cases:

```sh
CARGO_TARGET_DIR=target cargo bench --offline \
  --manifest-path crates/argmin/Cargo.toml --features legacy --bench compare_paths -- --quick
CARGO_TARGET_DIR=target cargo bench --offline \
  --manifest-path crates/argmin/Cargo.toml --features legacy --bench compare_paths -- --filter logistic
```

The old `compare_faer` example runs the same suite for compatibility.

## Cases

| Suite | Cases | Timed work |
| --- | --- | --- |
| `solver_including_setup` | 16, 128, 512 parameters; no penalty or L1 | New reference executor/solver versus new Faer workspace and function; both copy the same initial vector |
| `solver_reused_workspace` | Same objectives | Reference fit versus Faer fit with its workspace retained between fits; both copy the initial vector |
| `logistic_including_setup` | 256×9, 4,000×33, 20,000×9, 1,000×129; none, L1, L2, combined | Reference `faer_logistic_reg_legacy` versus `faer_logistic_reg_optimized`, including initialization and all per-fit scratch allocations |

The solver objective is a diagonal quadratic with known minimum and curvature
varying from 0.1 to approximately 10. The logistic datasets use seeded normal
features and Bernoulli responses drawn from a logistic model. The parameter count
includes the intercept. Data generation is outside all timings. Both paths use the
same initial vectors, tolerances, history size (10), iteration budgets and penalty
coefficients. Objective/gradient fusion is part of the optimized path.

The reused-workspace suite intentionally measures a different lifecycle from the
including-setup suite. It does not imply the reference path also retains history
or scratch across fits. Output-vector copying remains included in both paths.

## Measurement

Faer runs serially for both paths. This isolates implementation costs and makes
thread-local allocation counts complete for the measured fits; it does not measure
multithread scaling. The benchmark uses only existing dev dependencies.

Each case checks finite coefficients and agreement within an absolute tolerance
of 1e-5 before timing, then warms both paths with allocation measurements. It
calibrates a shared batch count (capped at 1,024 fits) against a 20 ms reference
batch, collects nine
samples per path, and alternates which path runs first. `--quick` uses 3 ms and
three samples. `black_box` consumes results. Allocation instrumentation is enabled
only for the separate allocation measurement, and counts allocation/reallocation
calls rather than bytes or peak memory. Timing includes returning and dropping fit
results. Run on an otherwise quiet machine; compare medians, not individual fits.

CSV rows report median/min/max nanoseconds per fit, allocation calls per fit,
speedup relative to that case's normal median, maximum coefficient difference,
batch repeat count and sample count. Allocation counts include fit setup except
in the explicitly named reused-workspace cases. The workspace regression tests
separately verify zero solver allocations after setup with a nonallocating
objective. The Python API uses the optimized path by default; the reference path is
compiled only when the comparison build enables `legacy`.
