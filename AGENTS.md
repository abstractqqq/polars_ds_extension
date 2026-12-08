# Instructions for AI agents

## Scope

This branch is an intentionally reduced linear-regression-only experiment.
Read `README.md`, `BINARY_SIZE.md`, and `CONTRIBUTING.md` before changing it.
Do not restore unrelated APIs or dependencies. Preserve Float32 and Float64,
weighted and regularized fits, inference, and rolling/recursive expressions.
Persistent Python models are removed. The stable ABI baseline is `abi3-py311`,
and Python metadata and CI must require Python 3.11 or newer.

Python expression wrappers live in `python/polars_ds/exprs/expr_linear.py`.
Rust plugins live in `src/num_ext/`; solvers live in `src/linear/`.
`src/stats_utils/` supports
regression inference. Keep its third-party license notices.

## Usage

Functions return Polars expressions. String arguments identify columns; compose
expressions in `select`, `with_columns`, and grouped or lazy queries. Inspect the
function docstring for dtype, null handling, and output semantics.

```python
import polars as pl
import polars_ds as pds

df = pl.DataFrame({"x": [0., 1., 2., 3.], "y": [1., 3., 5., 7.]})
result = df.select(pds.lin_reg("x", target="y", add_bias=True))
assert abs(result.item()[0] - 2.0) < 1e-10
```

NumPy is a test dependency only. There are no model classes or optional extras.
Read `SERDE.md` before changing plugin argument serialization.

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

## Change and validation process

1. Inspect the affected wrapper, plugin, solver, and tests. Keep behavior unchanged
   unless the task explicitly requires a change.
2. Activate a virtual environment and install `requirements.txt` and
   `tests/requirements-test.txt`. Use `rust-toolchain.toml`'s pinned toolchain.
3. Rebuild after Rust changes with `maturin develop --release --locked`.
4. Run affected tests, then `python -m pytest tests/test_*.py`,
   `cargo test --release --locked --example rcond_validation`,
   `cargo fmt --check`, and `pre-commit run --all-files` before submitting.
   Review auto-fixes. For documentation changes install
   `docs/requirements-docs.txt` and run `mkdocs build`.
5. Keep Python/Polars compatibility checks in `.github/workflows/python-tests.yml`.
   Lazy or streaming execution does not imply bounded-memory regression.
6. For dependency or build-profile changes, build a wheel, install it in isolation,
   test the wheel, and update `BINARY_SIZE.md` with commands, byte counts, and
   measurement limitations. Do not count test-only NumPy as a core dependency.
7. Keep project versions synchronized in `pyproject.toml`, `Cargo.toml`, the
   `polars_ds` entry in `Cargo.lock`, and the `polars-ds` entry in `uv.lock`.
   Preserve unrelated dependency pins. Installed `__version__` comes from metadata.
8. Summarize behavior, validation, performance tradeoffs, and significant AI usage
   in the pull request. This branch's CI does not publish to PyPI. Do not publish
   this reduced package under the full package's release identity.
