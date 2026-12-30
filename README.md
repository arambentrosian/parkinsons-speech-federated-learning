# Parkinson’s disease classification from speech

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](docs/setup.md) [![PyTorch](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white)](parkinson/pyproject.toml) [![Flower](https://img.shields.io/badge/Flower-1.36-FF7B00)](parkinson/pyproject.toml) [![Protocol checks](https://github.com/arambentrosian/parkinsons-speech-federated-learning/actions/workflows/protocol.yml/badge.svg?branch=main)](https://github.com/arambentrosian/parkinsons-speech-federated-learning/actions/workflows/protocol.yml)

**Diploma thesis · School of Electrical and Computer Engineering · National Technical University of Athens**

I built a PyTorch pipeline to compare centralized training with federated learning on Italian and Spanish speech. The task is binary classification of speakers with Parkinson’s disease (PD) and healthy controls (HC). The key design choice was to keep the same speakers in the test set when changing the training method or client count.

**151 speakers · 3,545 recordings · 36 archived runs** | [Training guide](docs/setup.md) · [Results CSV](reports/metrics.csv) · [Experiment runner](run_experiments.sh) · [Quick start](#quick-start)

## Results

In the two-site simulation, **Whisper Small with FedAvg classified 26 of 28 test speakers correctly**. Each client held one language. With the same encoder and FedOcw, which learns personalized client weights, the models classified 24 of 28 correctly.

### One language per client

Both sites contributed training and test speakers. These runs measure performance on new speakers from the two participating sites. Generalization to a third site remains untested.

| Frozen encoder | Strategy | Italian | Spanish | Combined accuracy |
| --- | --- | ---: | ---: | ---: |
| XLS-R 300M | FedAvg | 8/8 | 16/20 | 85.7% |
| XLS-R 300M | FedOcw | 7/8 | 15/20 | 78.6% |
| Whisper Small | FedAvg | 8/8 | 18/20 | 92.9% |
| Whisper Small | FedOcw | 7/8 | 17/20 | 85.7% |

~~~mermaid
xychart-beta
    title "Cross-site speaker accuracy (28 held-out speakers)"
    x-axis ["XLS-R FedAvg", "XLS-R FedOcw", "Whisper FedAvg", "Whisper FedOcw"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [85.7, 78.6, 92.9, 85.7]
~~~

The server selects the round using the mean validation accuracy of the two sites, giving each site equal weight. Combined test accuracy gives each **speaker** equal weight.

### Centralized and federated training within each language

Here, two simulated clients split the speakers from a single dataset. The effect of federation varied by encoder and language. With XLS-R on Italian speech, FedAvg gained one correct prediction. With Whisper on Spanish speech, it lost one.

| Dataset | Encoder | Centralized | FedAvg | Test speakers |
| --- | --- | ---: | ---: | ---: |
| Italian | XLS-R 300M | 87.5% | 100% | 8 |
| Italian | Whisper Small | 87.5% | 87.5% | 8 |
| Spanish NeuroVoz | XLS-R 300M | 75% | 75% | 20 |
| Spanish NeuroVoz | Whisper Small | 85% | 80% | 20 |

Both tables use audio only (E0) and seed 42. A single speaker changes Italian accuracy by 12.5 percentage points and Spanish accuracy by 5 points. These small test sets and a single seed limit conclusions about which method performs better. The models have no clinical validation.

The [full results](reports/metrics.csv) also cover FedProx, client counts of 2, 4 and 6, and the addition of age and sex (E3). Each run has separate recording and speaker rows, with accuracy, balanced accuracy, sensitivity, specificity and F1 on a 0–1 scale. The numbers come from the original thesis runs.

### Recording-level balanced accuracy

Each clip contributes separately here. Speakers with more clips have more influence within their class. These E0 runs use two clients for each federated strategy and seed 42.

| Dataset | Encoder | Centralized | FedAvg | FedOcw |
|---|---|---:|---:|---:|
| Italian | XLS-R | 88.84% | **98.32%** | 89.74% |
| Italian | Whisper | 88.79% | 89.70% | **91.38%** |
| NeuroVoz | XLS-R | 67.93% | 70.80% | **72.51%** |
| NeuroVoz | Whisper | **72.96%** | 72.24% | 72.39% |

[All 36 recording-level results](docs/results.md) include sensitivity, specificity and F1. Language and site vary together in cross-site runs, so these experiments cannot separate their effects.

## How the pipeline works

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

- **Preventing leakage.** The [split logic](parkinson/parkinson/splits.py) keeps all recordings from one speaker together. Centralized training pools matching client splits. Changing the number of clients redistributes speakers within each split.
- **Reusing computation.** The classifier learns a weighted mix of frozen encoder layers. Caching unpadded hidden states in float16 lets the training loop reuse them across epochs and rounds. The loader converts them to float32 for the classifier.
- **Comparing inputs.** E0 uses speech alone. E3 concatenates encoded age and sex with the pooled audio features. Both use the same [complete-metadata cohort](parkinson/parkinson/metadata.py) so changing the input features leaves the study population fixed.
- **Evaluating speakers.** The [speaker pooling code](parkinson/parkinson/metrics.py) averages recording probabilities for each speaker and predicts PD above 0.5. Clients send confusion counts so the server can compute pooled metrics. ROC-AUC requires prediction scores and is unavailable from counts alone.

### Cohort after filtering

| Dataset | Train speakers | Validation speakers | Test speakers | Recordings across splits |
| --- | ---: | ---: | ---: | ---: |
| Italian | 34 | 4 | 8 | 770 |
| Spanish NeuroVoz | 73 | 12 | 20 | 2,775 |

The runner targets a 20% speaker holdout for testing and reserves 12.5% of the remaining speakers for validation. Stratification and rounding affect the final counts. Use the runner for the reported protocol. The standalone Flower default of `val-size=0` uses test data for model selection.

## Quick start

From the repository root, run the synthetic tests with Python alone. No recordings, model downloads or GPU are needed.

~~~bash
(cd parkinson && python3 -m unittest discover -s tests -p 'test_*.py')
~~~

Five additional tests check speaker partitions, label consistency and scoring. Run them in a Python 3.12 environment with NumPy installed.

~~~bash
python3.12 -m pip install numpy==2.4.6
python3.12 -m unittest discover -s tests -v
~~~

To inspect the two-site results directly from the tracked CSV, run this snippet from the repository root.

~~~python
import csv

with open("reports/metrics.csv", newline="") as stream:
    for row in csv.DictReader(stream):
        if row["environment"] == "federated_cross_site" and row["level"] == "speaker":
            accuracy = float(row["accuracy"])
            print(row["model_name"], row["strategy"], f"{accuracy:.1%}")
~~~

## Code guide

| Component | Implementation |
| --- | --- |
| Speech encoders and classification head | [task.py](parkinson/parkinson/task.py) |
| Centralized training and checkpoint selection | [centralized_train.py](parkinson_centralized/centralized_train.py) |
| Local training and server orchestration | [client_app.py](parkinson/parkinson/client_app.py) · [server_app.py](parkinson/parkinson/server_app.py) |
| Personalized aggregation by quadratic programming | [fedocw_strategy.py](parkinson/parkinson/fedocw_strategy.py) |
| Shared text reports and aggregate export | [reporting.py](parkinson/parkinson/reporting.py) · [export_metrics.py](tools/export_metrics.py) |
| Speaker partitions and metrics | [splits.py](parkinson/parkinson/splits.py) · [metrics.py](parkinson/parkinson/metrics.py) · [evaluation.py](parkinson/parkinson/evaluation.py) |

See the [training guide](docs/setup.md) for private data requirements, environment setup and experiment commands.
