# Parkinson’s speech classification with federated learning

**Diploma thesis · Electrical and Computer Engineering · National Technical University of Athens**

Can a classifier trained across simulated sites match a centralized model when both are evaluated on exactly the same speakers? This project compares two frozen speech encoders, XLS-R 300M and Whisper Small, on Italian Parkinson’s Voice and Speech and Spanish NeuroVoz recordings.

[Experimental results](docs/results.md) · [Training guide](docs/setup.md) · [Speaker splitting](parkinson/parkinson/splits.py) · [FedOcw implementation](parkinson/parkinson/fedocw_strategy.py)

## What changed when training was federated?

Held-out **recording-level balanced accuracy** for audio-only runs with seed 42. Each row uses the same test speakers across all three methods. Federated runs use two simulated clients.

| Dataset | Encoder | Centralized | FedAvg | FedOcw |
|---|---|---:|---:|---:|
| Italian | XLS-R | 88.84% | **98.32%** | 89.74% |
| Italian | Whisper | 88.79% | 89.70% | **91.38%** |
| NeuroVoz | XLS-R | 67.93% | 70.80% | **72.51%** |
| NeuroVoz | Whisper | **72.96%** | 72.24% | 72.39% |

The largest difference was on Italian XLS-R, where FedAvg scored 9.48 percentage points above centralized training. With Whisper on NeuroVoz, centralized training led FedAvg by 0.72 points. The Italian test set contains 119 recordings from just 8 speakers, and NeuroVoz contains 514 from 20. Repeated recordings are correlated. These single-seed comparisons cannot establish a general advantage or clinical validity.

## How it works

1. **Keep speakers together.** Resolve recording aliases, partition speakers by class and hold out test speakers within each client. Pool the same partitions for centralized training. For 4 and 6 clients, redistribute whole speakers within each existing split.
2. **Encode speech.** Normalize and resample audio, then cache hidden states from a frozen transformer. Learn a weighted mixture of layers and concatenate attention, mean and standard-deviation pooling.
3. **Train the classification head.** E0 uses speech only. E3 adds an embedding of age and sex after pooling. Both use the same complete-metadata cohort to keep the comparison consistent.
4. **Evaluate.** Select checkpoints on validation data. Report recording metrics and average the predicted PD probabilities within each speaker for a second evaluation.

The cross-site experiment assigns one language dataset to each simulated client. Site and language vary together, so their effects cannot be separated. The simulation makes no formal privacy guarantee.

## Run the protocol tests

Python 3.12 and NumPy are enough for the synthetic checks. No recordings, GPU or model weights are required.

~~~bash
python -m pip install numpy
python -m unittest discover -s tests -v
~~~

For training, see the [Linux setup and data requirements](docs/setup.md). Individual recordings, participant metadata, alias corrections, checkpoints and predictions stay outside version control.

## Code map

| Location | Responsibility |
|---|---|
| [task.py](parkinson/parkinson/task.py) | Dataset loading, frozen encoders, pooling and classifier training |
| [splits.py](parkinson/parkinson/splits.py) | Common speaker partitions and client regrouping |
| [metadata.py](parkinson/parkinson/metadata.py) | Cohort matching and demographic feature encoding |
| [client_app.py](parkinson/parkinson/client_app.py) and [server_app.py](parkinson/parkinson/server_app.py) | Flower messages, local updates, aggregation and checkpoint selection |
| [centralized_train.py](parkinson_centralized/centralized_train.py) | Pooled baseline and local fine-tuning |
| [metrics.py](parkinson/parkinson/metrics.py) and [evaluation.py](parkinson/parkinson/evaluation.py) | Confusion counts, speaker pooling and model evaluation |
| [run_experiments.sh](run_experiments.sh) | Experiment orchestration |
