"""Reject execution-engine dependencies in the native plugin's active Cargo graph."""

import subprocess
from pathlib import Path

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

dataframe_code = []
for source in Path("src").rglob("*.rs"):
    for line_number, line in enumerate(source.read_text().splitlines(), start=1):
        code = line.split("//", 1)[0]
        if "DataFrame" in code or "df!" in code:
            dataframe_code.append(f"{source}:{line_number}")
if dataframe_code:
    raise SystemExit("Native plugin source contains DataFrame code: " + ", ".join(dataframe_code))

print("Native plugin contains no DataFrame code or Polars execution engines.")
