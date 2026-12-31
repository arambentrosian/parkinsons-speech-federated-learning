# Parkinson’s disease classification from speech

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](docs/setup.md) [![PyTorch](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white)](parkinson/pyproject.toml) [![Flower](https://img.shields.io/badge/Flower-1.36-FF7B00)](parkinson/pyproject.toml) [![Protocol checks](https://github.com/arambentrosian/parkinsons-speech-federated-learning/actions/workflows/protocol.yml/badge.svg?branch=main)](https://github.com/arambentrosian/parkinsons-speech-federated-learning/actions/workflows/protocol.yml)

Diploma thesis, National Technical University of Athens (School of Electrical and Computer Engineering), 2026.

This project compares centralized and federated learning for binary classification of Parkinson’s disease (PD) and healthy controls (HC) from speech. A common trainable classification head uses frozen XLS-R 300M and Whisper Small encoders. Experiments use ItalianPVS (Italian speech) and NeuroVoz (Spanish speech), with speaker-disjoint training, validation and test sets.

**[Full diploma thesis (PDF, in Greek)](docs/thesis.pdf)** | [Training guide](docs/setup.md) | [Archived results](reports/metrics.csv)

## Experimental phases and results

The four phases follow the thesis experimental design. All tables report **test accuracy (%) per recording**, rounded to one decimal place, from the original thesis experiments. E0 uses speech only; E3 adds age and sex.

### Phase 1 — Centralized training

For each frozen encoder, the classification head is trained separately on each dataset, without federation. These four experiments establish the baseline for later comparisons.

| Dataset | XLS-R 300M | Whisper Small |
| --- | ---: | ---: |
| ItalianPVS | 89.1% | 89.1% |
| NeuroVoz | 67.9% | 72.6% |

### Phase 2 — Federated learning

The same model and dataset combinations are evaluated using simulated federated clients. FedAvg and FedProx produce a shared global model; FedOcw produces personalized client models.

**Aggregation strategies** (two clients, E0)

| Dataset | Encoder | FedAvg | FedProx | FedOcw |
| --- | --- | ---: | ---: | ---: |
| ItalianPVS | XLS-R 300M | **98.3%** | 95.8% | 89.9% |
| ItalianPVS | Whisper Small | 89.9% | 90.8% | **91.6%** |
| NeuroVoz | XLS-R 300M | 71.0% | 65.4% | **72.8%** |
| NeuroVoz | Whisper Small | 72.4% | **73.3%** | 72.4% |

**Number of clients** (FedAvg, E0)

FedAvg is also evaluated with two, four and six clients, redistributing the same speakers without changing the train/validation/test sets.

| Dataset | Encoder | 2 clients | 4 clients | 6 clients |
| --- | --- | ---: | ---: | ---: |
| ItalianPVS | XLS-R 300M | 98.3% | 93.3% | 98.3% |
| ItalianPVS | Whisper Small | 89.9% | 91.6% | 89.9% |
| NeuroVoz | XLS-R 300M | 71.0% | 66.1% | 64.6% |
| NeuroVoz | Whisper Small | 72.4% | 71.6% | 71.8% |

### Phase 3 — Demographic metadata

Age and sex are added to the audio features before classification (E3) and compared with audio alone (E0), using FedAvg with two clients and the same participants in both conditions.

| Dataset | Encoder | E0 (audio) | E3 (audio + age + sex) |
| --- | --- | ---: | ---: |
| ItalianPVS | XLS-R 300M | 98.3% | 96.6% |
| ItalianPVS | Whisper Small | 89.9% | 89.1% |
| NeuroVoz | XLS-R 300M | 71.0% | 68.9% |
| NeuroVoz | Whisper Small | 72.4% | 73.0% |

### Phase 4 — Cross-site federated learning

Two clients train collaboratively: one holds ItalianPVS and the other NeuroVoz. FedAvg and FedOcw are compared for both encoders, with accuracy reported separately for each site's held-out recordings.

| Dataset | Encoder | FedAvg | FedOcw |
| --- | --- | ---: | ---: |
| ItalianPVS | XLS-R 300M | **91.6%** | 88.2% |
| ItalianPVS | Whisper Small | 84.9% | **90.8%** |
| NeuroVoz | XLS-R 300M | 68.5% | **71.6%** |
| NeuroVoz | Whisper Small | 71.6% | **73.0%** |

## Key findings

- Federated learning achieved competitive accuracy; FedAvg reached 98.3% on ItalianPVS with XLS-R 300M.
- Increasing the number of clients or adding demographic metadata did not consistently improve accuracy.
- FedOcw outperformed FedAvg in three of the four cross-site comparisons.

These findings are limited to the study datasets, small test cohorts, a single seed and simulated federation. The models are not clinically validated.

## How the training pipeline works

~~~mermaid
flowchart TD
    A["Recordings grouped by speaker"] --> B["Normalize audio and resample to 16 kHz"]
    B --> C["Frozen XLS-R or Whisper encoder"]
    C --> D["Cache hidden states and learn layer weights"]
    D --> E["Attention, mean and standard deviation pooling"]
    E --> F["Trainable classifier"]
    M["Age and sex in E3 only"] --> F
    F --> G["Centralized optimizer"]
    F --> H["Flower clients and server"]
    G --> I["Average PD probability per speaker"]
    H --> I
~~~

## Repository

- [`parkinson/`](parkinson/) — shared model pipeline and Flower client/server implementation.
- [`parkinson_centralized/`](parkinson_centralized/) — centralized training.
- [`run_experiments.sh`](run_experiments.sh) — experiment runner; see the [training guide](docs/setup.md) for setup and commands.

Recordings, participant metadata and checkpoints are excluded from Git. The repository includes synthetic protocol tests that do not require private data or a GPU.
