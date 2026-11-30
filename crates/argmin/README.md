# polars-ds optimization subcrate

Private fork of argmin providing L-BFGS (including OWL-QN L1 regularization)
and More–Thuente line search with concrete `faer::Mat<f64>` parameters and gradients.
Only column vectors are supported. The default build includes the optimized Faer
solver and its scalar line-search machinery. polars-ds uses this default build.

The reference executor, generic objective/state traits, observers, checkpointing,
L-BFGS and line-search adapters live under `legacy/`. Enable the `legacy` feature
to access `argmin::legacy::core` and `argmin::legacy::solver`. Their supporting
dependencies are optional. The shared More–Thuente scalar safeguards remain in
the default implementation and are also used by the legacy adapter.

See [VENDORED.md](VENDORED.md) for provenance. This is not a general-purpose
or drop-in compatible distribution of argmin.

The separate `solver::quasinewton::lbfgs_faer` function accepts a fused
`FaerObjective` and reusable `LbfgsFaerWorkspace`. It overwrites the parameter
column with the best point and returns cost, iteration count and termination.
History size is chosen when creating the workspace; reuse requires the same
parameter count. Objective evaluations overwrite the supplied gradient.

```rust,ignore
let mut scratch = LbfgsFaerWorkspace::new(weights.nrows(), 10)?;
let result = lbfgs_faer(&mut objective, weights.as_mut(),
    LbfgsFaerOptions::default(), &mut scratch)?;
```

For normal-versus-optimized timings and allocation counts, run
`cargo bench --manifest-path crates/argmin/Cargo.toml --features legacy --bench compare_paths`
from the repository root. See [benchmark cases and methodology](benches/README.md)
for filtering, CSV output and setup-versus-reused-workspace comparisons.

Test the default build and the optional reference build separately:

```sh
cargo test --manifest-path crates/argmin/Cargo.toml --no-default-features
cargo test --manifest-path crates/argmin/Cargo.toml --features legacy
```

polars-ds exposes a matching `legacy` feature for optional Rust-side reference
comparisons. Its Python logistic plugin always uses the optimized entry point.
