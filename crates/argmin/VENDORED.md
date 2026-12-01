# Provenance and maintenance

Copied from https://github.com/abstractqqq/argmin at commit
`77cbfe9ef6c04f03efbe50bdbfa24e4654cef68d`, the revision previously pinned
in polars-ds Cargo.lock (argmin 0.11.0 and argmin-math 0.5.1).

The original code is dual licensed MIT OR Apache-2.0. Both license texts and
source copyright notices are preserved in this directory. Local modifications
are distributed under the same terms.

Local changes:

- Retain only L-BFGS/OWL-QN and More–Thuente numerical algorithms.
- Replace parameter/gradient/scalar type parameters with Faer matrices and f64.
- Replace argmin-math operations with direct Faer operations; argmin-math and
  all alternate backends are removed.
- Update the two-loop recursion in place and call Faer's native `inner_prod`
  kernel directly. There is no local math wrapper or dot-product module.
- Retain the generic objective traits, executor, state, observers and checkpoint
  infrastructure so stopping criteria and best-parameter selection keep their
  upstream behavior.
- Remove unused development dependencies and obsolete generic solver tests.
  Logistic regression fixtures exercise the original locked implementation's
  outputs across unregularized, L1, L2 and elastic-net fits and iteration limits.

An additional `lbfgs_faer` entry point uses `FaerObjective::evaluate` to compute
cost and write the smooth gradient in one pass. `LbfgsFaerWorkspace` retains trial,
gradient, direction and circular history buffers across iterations and fits.
`more_thuente_faer` shares the reference's scalar safeguarding/interpolation code.
The new path bounds line-search evaluations, reports why it stopped, skips invalid
curvature pairs and returns the best accepted point on a failed search. These are
intentional differences from the reference executor path.

The allocation regression test verifies zero solver heap allocations after
workspace creation with an allocation-free objective, including L1 and circular
history wraparound. Objective implementations remain responsible for their own
scratch space. The separate polars-ds `faer_logistic_reg_optimized` function fuses
cost/gradient evaluation and reuses one prediction/residual buffer; the original
production logistic entry point now selects this optimized function. The reference
`faer_logistic_reg_legacy` entry point requires the `legacy` feature.

From the repository root:

```sh
cargo test --manifest-path crates/argmin/Cargo.toml --no-default-features
cargo test --manifest-path crates/argmin/Cargo.toml --features legacy
cargo check --offline
```

Release timing and allocation comparison (serial Faer, deterministic datasets;
see [benches/README.md](benches/README.md) for cases and methodology):

```sh
cargo bench --manifest-path crates/argmin/Cargo.toml --features legacy --bench compare_paths
```

All generic upstream infrastructure and reference solver adapters are physically
located in `src/legacy/` and gated at that module boundary. The default solver has
no imports from legacy; its error type is directly re-exported from anyhow.
`paste`, `num-traits`, `thiserror`, and `web-time` are direct dependencies only
when legacy is enabled. Optional legacy serde, ctrlc and rayon features also
enable legacy explicitly. Comparison benchmarks/examples require this feature.
