# Eager Rust Polars plugins

The full API uses eager Rust operations inside plugins. Host Polars retains
lazy planning, streaming and grouped-query scheduling.

See [the v0.15.0 development summary](dev_log/v0-14-1-to-v0-15-0/summary.md)
for the rationale, size/performance highlights, tradeoffs and feature audit.
Run `python scripts/check_eager_polars.py` to check the native dependency graph.
