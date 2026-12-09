"""Paired runtime comparison of installed PDS builds, including grouped execution.

Start workers in separate Python environments. Each prepares identical seeded
inputs outside the timer, warms the expression, and writes its result for
numerical comparison before timing. Samples alternate worker order; all builds
use the same call count per sample. JSON retains every sample and binary hash.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import traceback
import warnings

PROFILES = {
    "small": (64, 4, 0),
    "medium": (4096, 32, 0),
    "large": (100_000, 100, 0),
    "million": (1_000_000, 100, 0),
    "high_cardinality": (100_000, 10_000, 0),
    "groups_64x64": (4096, 8, 64),
    "groups_1000x64": (64_000, 8, 1000),
    "groups_2000x128": (256_000, 8, 2000),
}
OPERATIONS = [
    "roc_auc_distinct",
    "roc_auc_tied",
    "roc_curve",
    "binary_metrics",
    "confusion_metrics",
    "psi_numeric",
    "psi_discrete",
    "woe",
    "iv",
    "target_encode",
    "conditional_entropy",
    "chi2",
    "chi2_full",
    "f_test_1",
    "f_test_8",
    "xi_corr",
    "kendall_tau",
    "kaplan_meier",
    "lin_reg_fill_f64",
    "lin_reg_fill_f32",
]
# Additional adaptive-ROC stress cases are opt-in, preserving historical defaults.
ADAPTIVE_OPERATIONS = ["roc_auc_4096", "roc_curve_tied", "binary_metrics_distinct"]
GROUPED_OPERATIONS = [
    "roc_auc_tied",
    "binary_metrics",
    "confusion_metrics",
    "psi_discrete",
    "woe",
    "target_encode",
    "conditional_entropy",
    "chi2",
    "f_test_1",
    "xi_corr",
    "lin_reg_fill_f64",
    "lin_reg_fill_f32",
]


def worker():
    import numpy as np
    import polars as pl
    import polars_ds as pds
    import polars_ds.config as config
    import polars_ds._polars_ds as native
    from polars_ds.exprs.num import target_encode

    warnings.simplefilter("ignore")
    cache = {}
    run = None
    native_path = Path(native.__file__)
    metadata = {
        "python": sys.version,
        "executable": sys.executable,
        "polars": pl.__version__,
        "numpy": np.__version__,
        "pds": pds.__version__,
        "pds_path": pds.__file__,
        "native_path": str(native_path),
        "native_bytes": native_path.stat().st_size,
        "native_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
        "polars_threads": pl.thread_pool_size(),
        "affinity": sorted(os.sched_getaffinity(0)),
    }

    def frame(profile):
        if profile in cache:
            return cache[profile]
        n, cardinality, groups = PROFILES[profile]
        rng = np.random.default_rng(30481 + list(PROFILES).index(profile))
        data = {f"x{i}": rng.normal(size=n) for i in range(8)}
        data.update(
            {
                "label": np.arange(n, dtype=np.uint32) % 2,
                "score": rng.random(n),
                "tied": rng.integers(0, 16, n).astype(float) / 16,
                "category": rng.integers(0, cardinality, n),
                "secondary": rng.integers(0, 5, n),
                "baseline": rng.integers(0, cardinality, n),
                "duration": rng.integers(1, min(10_000, max(8, n // 10)), n).astype(float),
                "outer": np.arange(n) // (n // groups) if groups else np.zeros(n, dtype=np.int64),
            }
        )
        data["target"] = 1 + 2 * data["x0"] - 0.5 * data["x1"] + 0.01 * rng.normal(size=n)
        df = pl.DataFrame(data).with_columns(
            pl.col("category").cast(pl.String),
            pl.col("baseline").cast(pl.String),
        )
        mask = rng.random(n) < 0.1
        df = df.with_columns(pl.Series("x_null", data["x0"]).set(pl.Series(mask), None))
        cache[profile] = df
        return df

    def expression(name):
        if name.startswith("lin_reg_fill"):
            config.LIN_REG_EXPR_F64 = name.endswith("f64")
            expr = pds.lin_reg(
                "x_null",
                "x1",
                "x2",
                target="target",
                add_bias=True,
                null_policy="zero",
                solver="qr",
            )
            config.LIN_REG_EXPR_F64 = True
            return expr
        expressions = {
            "roc_auc_distinct": lambda: pds.query_roc_auc("label", "score"),
            "roc_auc_tied": lambda: pds.query_roc_auc("label", "tied"),
            "roc_auc_4096": lambda: pds.query_roc_auc(
                "label", (pl.col("score") * 4096).floor() / 4096
            ),
            "roc_curve_tied": lambda: pds.query_tpr_fpr("label", "tied"),
            "binary_metrics_distinct": lambda: pds.query_binary_metrics("label", "score"),
            "roc_curve": lambda: pds.query_tpr_fpr("label", "score"),
            "binary_metrics": lambda: pds.query_binary_metrics("label", "tied"),
            "confusion_metrics": lambda: pds.query_confusion_matrix(
                "label", "tied", all_metrics=True
            ),
            "psi_numeric": lambda: pds.psi_w_breakpoints("x0", "x1", [-1.0, 0.0, 1.0]),
            "psi_discrete": lambda: pds.psi_discrete("category", "baseline", return_report=True),
            "woe": lambda: pds.woe_discrete("category", "label"),
            "iv": lambda: pds.info_value_discrete("category", "label", return_sum=False),
            "target_encode": lambda: target_encode(
                "category", "label", min_samples_leaf=20, smoothing=10.0
            ),
            "conditional_entropy": lambda: pds.query_cond_entropy("category", "secondary"),
            "chi2": lambda: pds.chi2("category", "secondary"),
            "chi2_full": lambda: pds.chi2("category", "secondary", return_full=True),
            "f_test_1": lambda: pds.f_test("x0", group="category"),
            "f_test_8": lambda: pds.f_test(*[f"x{i}" for i in range(8)], group="category"),
            "xi_corr": lambda: pds.xi_corr("x0", "target", seed=42),
            "kendall_tau": lambda: pds.kendall_tau("x0", "target"),
            "kaplan_meier": lambda: pds.query_kaplan_meier_prob("label", "duration"),
        }
        return expressions[name]()

    print(json.dumps({"ok": True, "metadata": metadata}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request["command"] == "prepare":
                profile, operation = request["profile"], request["operation"]
                df = frame(profile)
                expr = expression(operation).alias("out")
                if PROFILES[profile][2]:
                    query = df.lazy().group_by("outer").agg(expr).sort("outer")

                    def run():
                        return query.collect(engine="in-memory")
                else:

                    def run():
                        return df.select(expr)

                result = run()
                start = time.perf_counter_ns()
                result = run()
                warm_ns = time.perf_counter_ns() - start
                # Canonicalize unspecified report order; outer groups are already sorted.
                if isinstance(result.schema["out"], pl.Struct):
                    result = result.unnest("out")
                if PROFILES[profile][2] and operation in {"woe", "target_encode", "psi_discrete"}:
                    result = result.with_columns(pl.col("out").list.sort())
                if not PROFILES[profile][2]:
                    result = result.sort(result.columns)
                result.write_ipc(request["result_path"])
                response = {
                    "ok": True,
                    "warm_ns": warm_ns,
                    "rows": result.height,
                    "schema": str(result.schema),
                }
            elif request["command"] == "sample":
                start = time.perf_counter_ns()
                for _ in range(request["loops"]):
                    run()
                response = {
                    "ok": True,
                    "ns_per_call": (time.perf_counter_ns() - start) / request["loops"],
                }
            else:
                raise ValueError("unknown command")
        except BaseException as exc:
            response = {
                "ok": False,
                "error": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
        print(json.dumps(response), flush=True)


class Worker:
    def __init__(self, name, python, package_path, threads, output):
        self.name = name
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        if package_path:
            env["PYTHONPATH"] = str(Path(package_path).resolve())
        env.update(
            POLARS_MAX_THREADS=str(threads),
            RAYON_NUM_THREADS=str(threads),
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        self.stderr = (output / f"{name}-threads{threads}.stderr.log").open("w")
        self.process = subprocess.Popen(
            [python, str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=True,
            env=env,
            bufsize=1,
        )
        self.metadata = self.receive()["metadata"]

    def receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"{self.name} worker exited: {self.process.poll()}")
        return json.loads(line)

    def call(self, **request):
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        return self.receive()

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=30)
        self.stderr.close()


def controller(args):
    import polars as pl
    from polars.testing import assert_frame_equal

    unknown = (
        set(args.operations.split(",")) - set(OPERATIONS + ADAPTIVE_OPERATIONS)
        if args.operations
        else set()
    )
    if unknown:
        raise ValueError(f"Unknown operations: {sorted(unknown)}")
    if args.control_name in {"eager", "pypi_014"}:
        raise ValueError("--control-name must distinguish the control from both builds")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    ipc = output / "outputs"
    ipc.mkdir(exist_ok=True)
    specifications = [
        ("pypi_014", args.old_python, None),
        ("eager", args.current_python, args.current_package),
    ]
    if args.control_package:
        specifications.append((args.control_name, args.current_python, args.control_package))
    workers = [
        Worker(name, python, package, args.threads, output)
        for name, python, package in specifications
    ]
    for field in ["python", "polars", "numpy", "polars_threads", "affinity"]:
        values = [w.metadata[field] for w in workers]
        if any(value != values[0] for value in values[1:]):
            for w in workers:
                w.close()
            raise ValueError(f"Unmatched benchmark environments for {field}: {values}")
    rng = random.Random(9981)
    profiles = args.profiles.split(",") if args.profiles else list(PROFILES)
    cases = [
        (profile, name)
        for profile in profiles
        for name in (
            args.operations.split(",")
            if args.operations
            else GROUPED_OPERATIONS
            if PROFILES[profile][2]
            else OPERATIONS
        )
    ]
    rng.shuffle(cases)
    report = {
        "threads": args.threads,
        "samples": args.samples,
        "target_sample_ms": args.sample_ms,
        "control_name": args.control_name,
        "operations": args.operations.split(",") if args.operations else OPERATIONS,
        "profiles": {key: PROFILES[key] for key in profiles},
        "workers": {w.name: w.metadata for w in workers},
        "load_average_start": os.getloadavg(),
        "cases": [],
    }
    try:
        for index, (profile, operation) in enumerate(cases):
            case = {"profile": profile, "operation": operation, "builds": {}, "comparisons": {}}
            order = workers.copy()
            rng.shuffle(order)
            for w in order:
                path = ipc / f"t{args.threads}-{profile}-{operation}-{w.name}.arrow"
                result = w.call(
                    command="prepare", profile=profile, operation=operation, result_path=str(path)
                )
                case["builds"][w.name] = {**result, "result_path": str(path), "samples_ns": []}
            eager = case["builds"]["eager"]
            for name in [w.name for w in workers if w.name != "eager"]:
                if name not in case["builds"]:
                    continue
                old = case["builds"][name]
                if old["ok"] and eager["ok"]:
                    try:
                        old_frame = pl.read_ipc(old["result_path"])
                        new_frame = pl.read_ipc(eager["result_path"])
                        if old_frame.schema != new_frame.schema:
                            raise AssertionError(
                                f"Schema mismatch: {old_frame.schema} != {new_frame.schema}"
                            )
                        # Nested struct/list equality can ignore float tolerances.
                        # Explode ordered lists so each floating field is compared
                        # numerically, after report ordering was canonicalized.
                        while isinstance(old_frame.schema.get("out"), pl.List):
                            old_frame = old_frame.explode("out")
                            new_frame = new_frame.explode("out")
                        if isinstance(old_frame.schema.get("out"), pl.Struct):
                            old_frame = old_frame.unnest("out")
                            new_frame = new_frame.unnest("out")
                        assert_frame_equal(
                            old_frame,
                            new_frame,
                            check_exact=False,
                            rel_tol=2e-5 if operation.endswith("f32") else 1e-7,
                            abs_tol=2e-5 if operation.endswith("f32") else 1e-9,
                        )
                        case["comparisons"][name] = "equivalent"
                    except Exception as exc:
                        case["comparisons"][name] = f"DIFFERENCE: {type(exc).__name__}: {exc}"
                else:
                    case["comparisons"][name] = "unavailable"
            valid = [w for w in workers if case["builds"][w.name]["ok"]]
            slowest = max((case["builds"][w.name]["warm_ns"] for w in valid), default=1)
            loops = max(1, min(256, math.ceil(args.sample_ms * 1_000_000 / slowest)))
            case["loops"] = loops
            for _ in range(args.samples):
                rng.shuffle(valid)
                for w in valid:
                    sample = w.call(command="sample", loops=loops)
                    if not sample["ok"]:
                        raise RuntimeError(sample)
                    case["builds"][w.name]["samples_ns"].append(sample["ns_per_call"])
            for result in case["builds"].values():
                samples = result["samples_ns"]
                if samples:
                    result["median_ms"] = statistics.median(samples) / 1_000_000
                    result["min_ms"] = min(samples) / 1_000_000
                    result["max_ms"] = max(samples) / 1_000_000
            report["cases"].append(case)
            (output / f"results-threads{args.threads}.json").write_text(
                json.dumps(report, indent=2)
            )
            statuses = ", ".join(
                f"{w.name}={case['builds'][w.name].get('median_ms', 'ERROR')}" for w in workers
            )
            print(f"{index + 1}/{len(cases)} {profile}/{operation}: {statuses}", flush=True)
    finally:
        for w in workers:
            w.close()
    report["load_average_end"] = os.getloadavg()
    (output / f"results-threads{args.threads}.json").write_text(json.dumps(report, indent=2))
    write_timings_csv(report, output / f"timings-threads{args.threads}.csv")


def write_timings_csv(report, path):
    """Retain diagnostics but suppress speedup claims for non-equivalent results."""
    control = report.get("control_name", "main_control")
    with Path(path).open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "profile",
                "operation",
                "threads",
                "pypi_014_ms",
                f"{control}_ms",
                "eager_ms",
                "speedup_vs_pypi",
                "speedup_vs_control",
                "equivalence_pypi",
                "equivalence_control",
            ]
        )
        for case in report["cases"]:
            values = {name: r.get("median_ms") for name, r in case["builds"].items()}
            eager = values.get("eager")
            writer.writerow(
                [
                    case["profile"],
                    case["operation"],
                    report["threads"],
                    values.get("pypi_014"),
                    values.get(control),
                    eager,
                    values["pypi_014"] / eager
                    if values.get("pypi_014")
                    and eager
                    and case["comparisons"].get("pypi_014") == "equivalent"
                    else None,
                    values[control] / eager
                    if values.get(control)
                    and eager
                    and case["comparisons"].get(control) == "equivalent"
                    else None,
                    case["comparisons"].get("pypi_014"),
                    case["comparisons"].get(control),
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--old-python")
    parser.add_argument("--current-python", default=sys.executable)
    parser.add_argument("--current-package")
    parser.add_argument("--control-package")
    parser.add_argument("--control-name", default="main_control")
    parser.add_argument("--operations", help="Comma-separated operation names to rerun")
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "results"))
    parser.add_argument("--profiles")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--sample-ms", type=float, default=10.0)
    parsed = parser.parse_args()
    if parsed.worker:
        worker()
    else:
        if not parsed.old_python or not parsed.current_package:
            parser.error("--old-python and --current-package are required")
        controller(parsed)
