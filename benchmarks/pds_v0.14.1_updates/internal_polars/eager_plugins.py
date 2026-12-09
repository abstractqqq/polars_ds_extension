"""Small timing checks for the eager migration; run separately for each installed wheel.

Data generation is outside the timer. Results depend on hardware, scheduling,
and grouping shape; this script is not a general performance benchmark.
"""

import argparse
import json
import statistics
import time

import numpy as np
import polars as pl
import polars_ds as pds
from polars_ds.exprs.num import target_encode


def measure(rows=50_000, repeats=9):
    rng = np.random.default_rng(822)
    frame = pl.DataFrame(
        {
            "g": rng.integers(0, 100, rows),
            "y": rng.integers(0, 2, rows),
            "score": rng.random(rows),
            "x": rng.normal(size=rows),
            "z": rng.integers(0, 10, rows),
        }
    )
    queries = {
        "roc_auc_distinct_scores": pds.query_roc_auc("y", "score"),
        "target_encoding_100_categories": target_encode("g", "y"),
        "woe_100_categories": pds.woe_discrete("g", "y"),
        "conditional_entropy": pds.query_cond_entropy("g", "z"),
        "f_test": pds.f_test("x", group="g"),
    }
    results = {}
    for name, expr in queries.items():
        for _ in range(2):
            frame.select(expr)
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            frame.select(expr)
            samples.append(time.perf_counter() - start)
        results[name] = statistics.median(samples) * 1_000
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if args.rows <= 0 or args.repeats <= 0:
        parser.error("rows and repeats must be positive")
    print(json.dumps(measure(args.rows, args.repeats), indent=2))
