# Instructions for AI agents

## Scope and repository map

`polars_ds` (installed as `polars-ds`) provides data science expressions and
transformation pipelines for Polars. Python wrappers call a Rust extension built
with Maturin and PyO3. Read `CONTRIBUTING.md` before changing the package.

- `python/polars_ds/exprs/`: public expression wrappers; exported through
  `exprs/__init__.py` and `polars_ds/__init__.py`.
- `python/polars_ds/pipeline/`: reusable transformations and fitted pipelines.
- `python/polars_ds/linear_models.py`: persistent model interfaces.
- `src/`: Rust implementations and Polars plugins.
- `crates/argmin/`: local optimization dependency; change only when required.
- `tests/`: Python regression tests and compatibility checks.
- `examples/`, `docs/`, `maths/`, `benchmarks/`: usage, API documentation,
  mathematical explanations, and performance evidence.

## Using the package

Install the published package with `python -m pip install polars-ds`. Optional
extras are `plot`, `models`, `compat`, and `all`; for example,
`python -m pip install 'polars-ds[plot]'` installs visualization dependencies.
Python requirements and Polars version exclusions are defined in `pyproject.toml`.

Import Polars as `pl` and this package as `pds`. Most expression functions return
`pl.Expr`; evaluate them in `select`, `with_columns`, or `group_by(...).agg(...)`.
String arguments generally identify columns. Use `pl.lit(...)` for literal values
where an expression is expected. Check the individual function's signature and
docstring for supported dtypes, null handling, output shape, and defaults.

Compare each row with a literal string:

```python
import polars as pl
import polars_ds as pds

words = pl.DataFrame({"word": ["apple", "apply", "pear"]})
distances = words.select(
    pds.str_leven("word", pl.lit("apple")).alias("distance")
)
assert distances["distance"].to_list() == [0, 1, 4]
```

Compute metrics per group using a lazy query:

```python
scores = pl.DataFrame({
    "segment": ["a", "a", "b", "b"],
    "actual": [0, 1, 0, 1],
    "predicted": [0.1, 0.9, 0.2, 0.8],
})
metrics = (
    scores.lazy()
    .group_by("segment")
    .agg(
        pds.query_roc_auc("actual", "predicted").alias("auc"),
        pds.query_log_loss("actual", "predicted").alias("log_loss"),
    )
    .collect()
)
assert metrics["auc"].to_list() == [1.0, 1.0]
```

Fit a regression within a query:

```python
data = pl.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [1.0, 3.0, 5.0, 7.0]})
result = data.select(
    pds.lin_reg("x", target="y", add_bias=True, return_pred=True).alias("fit")
).unnest("fit")
```

For fitted preprocessing, use `Blueprint` and `Pipeline` from
`polars_ds.pipeline`; see `examples/pipeline.ipynb` and
`SKLEARN_COMPATIBILITY.md`. Fit transformations on training data and reuse the
materialized pipeline for validation and inference.

## Conduct and contribution requirements

Apply these rules together with `CONTRIBUTING.md`:

- Communicate respectfully. Discuss technical disagreements using reproducible
  examples, mathematical reasoning, and evidence.
- Keep changes focused. Preserve unrelated work and avoid cosmetic rewrites.
  Documentation changes should correct errors or add useful explanations.
- Understand and explain generated code. For mathematical changes, document the
  algorithm, assumptions, and supporting references. Disclose substantial AI
  authorship in the pull request, as required by `CONTRIBUTING.md`.
- Support feature changes with a correctness argument and at least one Python
  test. Compare numerical results with established libraries where appropriate.
- Evaluate performance against relevant NumPy, SciPy, or scikit-learn operations.
  Explain known tradeoffs; slower code may be acceptable when it adds convenience.
- Justify Rust `unwrap()` calls and `unsafe` blocks. Prefer explicit errors for
  invalid user inputs. Consider dependency size and reuse before adding packages.
- Report checks actually run, their results, and any limitations. Never invent
  benchmark results or claim an unexecuted check passed.

## Updating the package

1. Inspect the affected Python API, Rust implementation, tests, and documentation.
   Preserve public behavior unless the requested change requires otherwise.
2. Create or activate a virtual environment. Use the Rust toolchain pinned in
   `rust-toolchain.toml`; do not substitute another toolchain without a reason.
   The following commands are for a POSIX shell:

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   python -m pip install -r tests/requirements-test.txt
   maturin develop --release --locked
   ```

   `make requirements` also installs documentation dependencies. On Windows,
   activate `.venv\Scripts\Activate.ps1` from PowerShell instead.
3. Implement the change at the appropriate layer. For a new Rust plugin, follow
   neighboring plugin registration and Python wrapper patterns, expose its public
   API, and document its arguments and output. Add regression tests for relevant
   nulls, dtypes, empty inputs, groups, and execution modes.
4. Rebuild with `maturin develop --release --locked` after Rust changes. Run the
   affected tests first, then the full suite before submitting package changes:

   ```sh
   python -m pytest tests/test_metrics.py  # Example targeted test file
   python -m pytest tests/test_*.py
   cargo fmt --check
   pre-commit run --all-files
   ```

   Run `cargo fmt` to correct Rust formatting. Pre-commit hooks may modify files;
   review those changes and rerun checks. Add test dependencies to
   `tests/requirements-test.txt` when needed.
5. For compatibility-sensitive changes, follow `.github/workflows/python-tests.yml`.
   It defines the Python/Polars matrix, minimum-version contracts, notebook and
   documentation checks, lazy execution checks, and Rust validation. Whole-column
   plugins can materialize input during streaming; do not promise bounded memory
   merely because a query runs with the streaming engine.
6. Update relevant docstrings, documentation, and examples. For documentation
   changes, install `docs/requirements-docs.txt` and run `mkdocs build`.
7. Describe the final behavior, rationale, validation, and substantial AI usage
   in the pull request. Identify any compatibility or performance limitations.

## Native execution architecture

Use eager Rust Series/DataFrame operations and numerical kernels inside plugins.
The host Python Polars runtime owns lazy planning, grouping, and streaming.
Do not enable Rust `polars/lazy`, `polars/streaming`, or `pyo3-polars/lazy`.
Enable Object dtype support through `polars-core/object`; the umbrella
`polars/object` feature also enables `polars-expr`. Run
`python scripts/check_eager_polars.py` after dependency changes. `polars-plan`
remains a dependency of plugin derive/schema support; it is not a justification
for embedding an execution engine. Python wrappers may still compose lazy
expressions and pipelines. Whole-column plugins retain their materialization
requirements.

## Version updates and releases

Keep the project version synchronized in these four locations:

- `[project].version` in `pyproject.toml`.
- `[package].version` in `Cargo.toml`.
- The `polars_ds` package entry in `Cargo.lock`.
- The editable `polars-ds` package entry in `uv.lock`.

Use `0.15.0` in package metadata and `v0.15.0` for the corresponding release tag.
Do not replace matching versions of unrelated dependencies or rewrite historical
benchmark records. For a version-only update, preserve dependency resolutions.
`polars_ds.__version__` reads installed distribution metadata; rebuild or
reinstall before checking it.

Before release, complete the checks above and review both GitHub workflows.
`.github/workflows/CI.yml` builds and smoke-tests the source distribution and
platform wheels. Its release job uploads artifacts to PyPI on tag pushes; its tag
filter accepts any tag. Manual workflow dispatch builds artifacts but does not
publish unless the run uses a tag ref. Push a release tag or publish artifacts
only when the user has authorized a release. A request to bump the version alone
does not authorize publication.
