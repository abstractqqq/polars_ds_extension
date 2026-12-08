# Linear regression binary size experiment

This branch retains the regression API listed in `README.md`. It measures scope
reduction with the existing release profile: optimization level 3, one codegen
unit, fat LTO, and symbol stripping. It does not establish an absolute minimum:
Float32, inference reports, persistent models, and parallel dense solvers are
still included. No size-oriented optimization profile or solver rewrite was used.

## Reproduce

From an activated virtual environment with Maturin installed:

```sh
CARGO_BUILD_JOBS=2 maturin build --release --locked \
  --interpreter .venv/bin/python --out dist
python scripts/measure_wheel.py dist/polars_ds-0.14.1-*.whl
```

The measurement script reports exact compressed wheel size, total uncompressed
payload, extension size, and SHA-256. Run it separately on each platform's wheel;
results depend on compiler, target, system libraries, and build flags.

## Local result

| Artifact | Bytes | MiB |
| --- | ---: | ---: |
| Native extension, uncompressed | 18,090,192 | 17.25 |
| Complete wheel, compressed | 5,904,504 | 5.63 |
| Complete wheel payload, uncompressed | 18,525,939 | 17.67 |

Wheel SHA-256:
`c05a4800892eaa899a9753fca47f176ffa4230ffae53408339eb51f0e385d6d3`.

The pre-existing full local extension was 63,098,128 bytes (60.18 MiB). Its
provenance and build flags were not reconstructed, so it is a reference point,
not a controlled before/after benchmark. The reduced extension is approximately
71% smaller than that reference.

Measured on Linux x86-64 with glibc 2.44, Python 3.10.19, Rust
`1.96.0-nightly (48cc71ee8 2026-03-31)` (the pinned `nightly-2026-04-01`
toolchain), and Python Polars 2.0.0. The locally built wheel is tagged
`cp39-abi3-manylinux_2_39_x86_64`: it requires glibc 2.39 or newer.

## What the numbers exclude

These sizes cover PDS alone, including the bundled native extension. Python
Polars and optional NumPy are separate installations. In this measurement
environment the Polars Python directory occupied 8,062,829 bytes and its native
runtime directory occupied 186,872,639 bytes (about 186 MiB combined, including
local bytecode). These are installed-directory measurements, not wheel sizes.
The Python interpreter and operating-system libraries are also excluded.

This wheel has not been validated on AWS Lambda. Build and test within the
intended deployment environment, matching its CPU architecture and glibc baseline;
do not deploy this host's wheel merely because it is Linux. Use the target's
wheel to measure the complete installed deployment, including Polars. This
experiment does not change whole-column regression into a bounded-memory solver.

## Validation

The built wheel was installed into a separate directory, with its import path
and native extension path verified before running the retained tests. The Python
suite compares results with NumPy, scikit-learn, and statsmodels, and exercises
Float32/Float64, weights, regularization, null policies, grouped fits, rolling and
recursive fits, and reports. The standalone Rust example validates rcond across
block sizes, rank deficiencies, and extreme scales.

Final checks: 529 Python tests passed against the installed wheel; all 529 also
passed through the lazy-execution test harness. All six Rust rcond validation
tests passed. Pre-commit lint/format hooks, `cargo fmt --check`, `git diff --check`,
and `mkdocs build` passed. Wheel and source-distribution builds succeeded; the
source archive was inspected for removed modules and vendored optimizer files.

Neither a tag nor a PyPI release is created for this experiment; the branch's
wheel CI only builds artifacts.
