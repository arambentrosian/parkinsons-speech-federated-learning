# Running the thesis experiments

## Environment

Use Linux with Bash, Python 3.12, an FFmpeg installation compatible with TorchCodec and enough memory for the encoder caches. Model downloads require access to the Hugging Face model hub or a populated cache. From the repository root, create separate environments to match the launcher.

~~~bash
(cd parkinson && python3.12 -m venv .venv && .venv/bin/python -m pip install -e .)
(cd parkinson_centralized && python3.12 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt)
~~~

The Flower project pins the versions used for the experiments. For simulation, configure a Flower connection named local-simulation-2c with two virtual SuperNodes. Use local-simulation-4c or local-simulation-6c with the corresponding number for scaling runs. Ensure the workers can read the same absolute data paths and inherit the environment below.

## Private inputs

Obtain authorized copies of the datasets separately. PD_DATA_ROOT defaults to the repository root for an editable installation. Keep private inputs outside the checkout when possible.

~~~bash
export PD_DATA_ROOT=/absolute/path/to/flower_parkinson
export PD_ALIAS_FILE=/absolute/path/to/private/aliases.json
~~~

| Path relative to PD_DATA_ROOT | Contents |
|---|---|
| dataset/test/HC and dataset/test/PD | Italian WAV files by class |
| metadata/italian | 15 YHC.xlsx, Tab 3.xlsx and TAB 5.xlsx |
| neurovoz_v3/data/metadata | metadata_hc.csv and metadata_pd.csv |
| neurovoz_v3 | Files at the relative paths in the Audio column |

Italian data requires a private JSON object mapping alternate speaker IDs to verified canonical IDs. The parser lowercases the 11-character ID or uses the original filename if parsing fails. For example, a **synthetic** entry is `{"abcdefgh80m":"abcdfegh80m"}`. The thesis used seven verified corrections. A missing file stops Italian processing to avoid silently splitting a participant. Exact reproduction requires those private corrections. Spanish-only runs do not need the Italian map.

## Commands

~~~bash
# Centralized audio-only baseline, both encoders
METADATA=false ./run_experiments.sh central spanish

# FedAvg with and without demographics
./run_experiments.sh fl italian

# Scale clients while keeping holdout speakers fixed
FL_CLIENTS=4 METADATA=false ./run_experiments.sh fl spanish

# FedProx and cross-site personalized training
FL_STRATEGY=fedprox PROXIMAL_MU=0.001 METADATA=false ./run_experiments.sh fl italian
FL_STRATEGY=fedocw XSITE_STEPS=fl ./run_experiments.sh xsite
~~~

The launcher sets validation to 12.5% of the training speakers after the 20% test split. Direct entry points default to the older protocol with no validation split. Use the launcher for comparisons. Results appear under each training folder in results/experiments. Logs, matching reports and prediction files can identify participants. Keep them private.

The original integration tests require both datasets and the historical legacy_results checkpoints. Run them in the training environment with `(cd parkinson && .venv/bin/python tests/smoke_metadata.py)`. Add --backbone to run encoder forward passes.
