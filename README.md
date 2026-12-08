# Polars DS: linear regression only

This experimental `v0.14.1-lin-reg-only` branch measures the footprint of a
expression-only build for Python 3.11 and newer. It is deliberately incompatible with the full package.
The distribution name (`polars_ds`), import name, and version (`0.14.1`) are
unchanged; install its wheel in a separate environment. This branch is not a
separate published PyPI release.

Retained functionality:

- `lin_reg`, `lin_reg_w_rcond`, and `simple_lin_reg`: ordinary and weighted least
  squares, multiple targets, ridge, lasso, elastic net, and nonnegative fits.
- `lin_reg_report`: coefficients, standard errors, and inference.
- `recursive_lin_reg`, `rolling_lin_reg`, and `rolling_lin_reg_1d`.
- Float64 and Float32 expression backends, controlled by
  `polars_ds.config.LIN_REG_EXPR_F64`.

Removed functionality includes persistent Python regression models (`LR`,
`ElasticNet`, and `OnlineLR`), logistic, quantile, generalized and mixed models,
preprocessing pipelines, compatibility adapters, statistics unrelated to regression
reports, metrics, random generation, string operations, nearest neighbors,
splines, FFT, and expression expansion. Use NumPy to generate test data.

## Example

```python
import polars as pl
import polars_ds as pds

frame = pl.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [1.0, 3.0, 5.0, 7.0]})
coefficients = frame.select(pds.lin_reg("x", target="y", add_bias=True))
# Coefficients are ordered [x coefficient, intercept]: [2.0, 1.0].
predictions = frame.lazy().select(
    pds.lin_reg("x", target="y", add_bias=True, return_pred=True).alias("fit")
).collect().unnest("fit")
```

## Build and validate

Use the pinned toolchain in `rust-toolchain.toml`. In a POSIX shell:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r tests/requirements-test.txt
maturin develop --release --locked
python -m pytest tests/test_*.py
cargo test --release --locked --example rcond_validation
cargo fmt --check
pre-commit run --all-files
maturin build --release --locked --out dist
```

See `AGENTS.md` and `CONTRIBUTING.md` for contribution requirements. API references
are in `docs/expr_linear.md`.

## Size experiment

See `BINARY_SIZE.md` for measurements and their limits. Release builds retain
`strip = true`, one codegen unit, and fat LTO. No CPU-specific `RUSTFLAGS` are
needed for local measurements. The direct Rust Polars dependency enables only
`dtype-struct`, with default features disabled. `pyo3-polars` enables `derive` and
`dtype-struct`, without its `lazy` feature. Plugin derive still brings in parts
of Polars planning transitively. Faer retains dense linear algebra and Rayon,
with sparse algebra disabled. Regression reports retain the internal Student-t,
beta, gamma, and normal distribution helpers and their original license notices.

The extension and wheel sizes exclude the separately installed Python Polars
runtime. NumPy is used by tests, not required by this package. Measure the full
set of dependencies when evaluating a complete deployment. The resulting wheel must match the deployment's OS and CPU
architecture; a local Linux wheel alone does not establish Lambda compatibility.

The Python stable ABI baseline is `abi3-py311`; wheel tags start with
`cp311-abi3`. See `SERDE.md` for the plugin argument decoder investigation.

## License and credits

MIT; see `LICENSE.txt`. Dense linear algebra uses Faer. The internal distribution
helpers include MIT-licensed code from Statrs; attribution is retained in
`src/stats_utils/mod.rs`.
