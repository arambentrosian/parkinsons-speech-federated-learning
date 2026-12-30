# Training with authorized data

This repository contains source code and aggregate metrics. Recordings, participant metadata, identity mappings and model checkpoints remain private. Simulated federation does not guarantee privacy.

### Environment

Use Linux with Bash, Python 3.12 (original environment 3.12.3), FFmpeg libraries compatible with TorchCodec and enough memory for the pretrained models. The first model load needs access to Hugging Face or an existing cache. Run all commands from the repository root.

~~~bash
python3.12 -m venv parkinson/.venv
python3.12 -m venv parkinson_centralized/.venv
(cd parkinson && .venv/bin/python -m pip install -e .)
(cd parkinson_centralized && .venv/bin/python -m pip install -r requirements.txt)
~~~

The Flower project pins the research dependencies in [pyproject.toml](../parkinson/pyproject.toml). The centralized environment installs the same package in editable mode.

### Private inputs

Supply authorized local copies outside Git. Set absolute paths in every process that reads data, including Flower simulation workers. For the thesis archive, run these commands from the repository root. Adapt the paths if your checkout is elsewhere.

~~~bash
export PD_DATA_ROOT="$(cd ../../03_Datasets && pwd)"
export PD_LEGACY_ROOT="$(cd ../flower_parkinson && pwd)"  # optional checkpoint checks
export PD_ITALIAN_ALIASES="$(cd ../private && pwd)/italian_aliases.json"
~~~

In the archive layout, keep the three original cohort directories under `Italian/Italian Parkinson's Voice and speech` and the NeuroVoz data under `Spanish_NeuroVoz/data`. The loader maps both control cohorts to HC and sorts each class by filename. The code detects this layout automatically when the project is in `02_Source_Code` next to `03_Datasets`. Do not share full paths or logs containing participant directory names.

The original flat layout is also supported. Set `PD_DATA_ROOT` to its parent directory containing the following paths.

| Location below PD_DATA_ROOT | Required contents |
| --- | --- |
| dataset/test/HC and dataset/test/PD | Italian WAV files grouped by class |
| metadata/italian | 15 YHC.xlsx, Tab 3.xlsx and TAB 5.xlsx |
| neurovoz_v3/data/metadata | metadata_hc.csv and metadata_pd.csv |
| neurovoz_v3 | Recordings at the relative paths in the Audio column |

The loader also accepts the prior `PD_ALIAS_FILE` setting or `PD_DATA_ROOT/private/aliases.json` when `PD_ITALIAN_ALIASES` is unset. Italian runs require the private JSON object mapping seven verified aliases to canonical speaker IDs. Without it, the loader stops to avoid splitting one speaker across groups. Spanish-only runs do not need that file. Both E0 and E3 experiments with validation require the corresponding cohort metadata. Keep raw logs, matching reports, checkpoints and individual predictions private.

### Run experiments

The smoke test checks both datasets. Add `--backbone` to exercise the encoders or `--legacy` to check trusted historical checkpoints under `PD_LEGACY_ROOT/legacy_results` (defaults to `PD_DATA_ROOT/legacy_results`). The Spanish training example only requires NeuroVoz and its metadata.

~~~bash
(cd parkinson && .venv/bin/python tests/smoke_metadata.py)
METADATA=false ./run_experiments.sh central spanish
~~~

Federated commands require a configured Flower SuperLink simulation connection named local-simulation-2c in ~/.flwr/config.toml with two virtual SuperNodes. Use a matching connection for 4 or 6 clients. Allocate CPU and GPU resources for your hardware. The original machine configuration is external to this repository.

~~~bash
METADATA=false ./run_experiments.sh fl spanish
FL_STRATEGY=fedprox PROXIMAL_MU=0.001 ./run_experiments.sh fl italian
FL_CLIENTS=4 METADATA=false ./run_experiments.sh fl italian
XSITE_STEPS=fl FL_STRATEGY=fedavg ./run_experiments.sh xsite
XSITE_STEPS=fl FL_STRATEGY=fedocw ./run_experiments.sh xsite
~~~

The cross-site experiment assigns one dataset to each of two clients. The runner also supports local, pooled and local fine-tuning steps. Training writes to each project's results/experiments directory. To review a new aggregate export before replacing the tracked summary:

~~~bash
python3.12 tools/export_metrics.py . > /tmp/thesis-metrics-review.csv
~~~
