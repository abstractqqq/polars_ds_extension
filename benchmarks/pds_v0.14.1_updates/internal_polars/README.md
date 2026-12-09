# Internal eager Polars experiments

This directory contains benchmarks and investigations for the PDS 0.14.1 native
execution changes. Production plugin code remains under `src/`.

- [Runtime comparison against PyPI 0.14.0](eager_runtime_v014.md).
- [All 188 comparison timings](eager_runtime_v014.csv).
- [Runtime heatmap](results/speedups.png).
- `compare_eager_runtime.py`: isolated, paired whole-expression runner.
- `plot_eager_runtime.py`: optional Matplotlib renderer for those results.
- `eager_plugins.py`: the earlier small timing sanity check.
- [ROC AUC recovery options and kernel results](roc_auc_options.md).
- [Adaptive ROC production results](adaptive_roc_results.md).
- `roc_auc_prototypes/`: independent safe-Rust, dataframe-free experiments.
- `results/`: captured samples, metadata, figures, and prototype timings.

Large complete-output Arrow captures and worker stderr logs are retained locally
but excluded from Git by this directory's `.gitignore`. Raw metadata records the
original interpreter/native paths as provenance; temporary environments may no
longer exist. Recorded result paths point to the relocated Arrow captures.

The comparison runner defaults to this directory's `results/`. The plotting
script defaults to `speedups.png` within the results directory passed to it.
See the reports for environment setup and reproduction commands.
