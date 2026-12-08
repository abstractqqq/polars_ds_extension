"""Reject execution-engine dependencies in the native plugin's active Cargo graph."""

import subprocess

output = subprocess.check_output(
    [
        "cargo",
        "tree",
        "--locked",
        "--offline",
        "--edges",
        "normal",
        "--prefix",
        "none",
        "--format",
        "{p}",
    ],
    text=True,
)
packages = {line.split()[0] for line in output.splitlines() if line.split()}
engines = {"polars-lazy", "polars-expr", "polars-mem-engine", "polars-ooc", "polars-stream"}
unexpected = sorted(packages & engines)
if unexpected:
    raise SystemExit(f"Unexpected Polars execution-engine dependencies: {', '.join(unexpected)}")
print("Native dependency graph contains no Polars lazy, expression, or streaming engines.")
