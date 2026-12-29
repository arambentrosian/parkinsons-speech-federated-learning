# Held-out recording scores

Percentages from the saved metrics for each run. Cross-site rows pool recordings across sites. The FedProx runs use μ = 0.001.

| Dataset | Encoder | Input | Method | Clients | Seed | Clips | Acc | BA | Sens | Spec | F1 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| italian | wav2vec2-xls-r-300m | E0 | centralized | - | 42 | 119 | 89.08 | 88.84 | 79.31 | 98.36 | 87.62 |
| italian | wav2vec2-xls-r-300m | E0 | fedavg | 2 | 42 | 119 | 98.32 | 98.32 | 98.28 | 98.36 | 98.28 |
| italian | wav2vec2-xls-r-300m | E0 | fedavg | 4 | 42 | 119 | 93.28 | 93.1 | 86.21 | 100.0 | 92.59 |
| italian | wav2vec2-xls-r-300m | E0 | fedavg | 6 | 42 | 119 | 98.32 | 98.32 | 98.28 | 98.36 | 98.28 |
| italian | wav2vec2-xls-r-300m | E0 | fedocw | 2 | 42 | 119 | 89.92 | 89.74 | 82.76 | 96.72 | 88.89 |
| italian | wav2vec2-xls-r-300m | E0 | fedprox | 2 | 42 | 119 | 95.8 | 95.77 | 94.83 | 96.72 | 95.65 |
| italian | wav2vec2-xls-r-300m | E3 | fedavg | 2 | 42 | 119 | 96.64 | 96.59 | 94.83 | 98.36 | 96.49 |
| italian | wav2vec2-xls-r-300m | E3 | fedprox | 2 | 42 | 119 | 96.64 | 96.59 | 94.83 | 98.36 | 96.49 |
| italian | whisper-small | E0 | centralized | - | 42 | 119 | 89.08 | 88.79 | 77.59 | 100.0 | 87.38 |
| italian | whisper-small | E0 | fedavg | 2 | 42 | 119 | 89.92 | 89.7 | 81.03 | 98.36 | 88.68 |
| italian | whisper-small | E0 | fedavg | 4 | 42 | 119 | 91.6 | 91.38 | 82.76 | 100.0 | 90.57 |
| italian | whisper-small | E0 | fedavg | 6 | 42 | 119 | 89.92 | 89.7 | 81.03 | 98.36 | 88.68 |
| italian | whisper-small | E0 | fedocw | 2 | 42 | 119 | 91.6 | 91.38 | 82.76 | 100.0 | 90.57 |
| italian | whisper-small | E0 | fedprox | 2 | 42 | 119 | 90.76 | 90.52 | 81.03 | 100.0 | 89.52 |
| italian | whisper-small | E3 | fedavg | 2 | 42 | 119 | 89.08 | 88.79 | 77.59 | 100.0 | 87.38 |
| italian | whisper-small | E3 | fedprox | 2 | 42 | 119 | 91.6 | 91.38 | 82.76 | 100.0 | 90.57 |
| italian,spanish | wav2vec2-xls-r-300m | E0 | fedavg | 2 | 42 | 633 | 72.83 | 72.7 | 76.99 | 68.4 | 74.48 |
| italian,spanish | wav2vec2-xls-r-300m | E0 | fedocw | 2 | 42 | 633 | 74.72 | 74.69 | 75.77 | 73.62 | 75.54 |
| italian,spanish | whisper-small | E0 | fedavg | 2 | 42 | 633 | 74.09 | 73.97 | 77.91 | 70.03 | 75.6 |
| italian,spanish | whisper-small | E0 | fedocw | 2 | 42 | 633 | 76.3 | 76.39 | 73.62 | 79.15 | 76.19 |
| spanish | wav2vec2-xls-r-300m | E0 | centralized | - | 42 | 514 | 67.9 | 67.93 | 67.16 | 68.7 | 68.57 |
| spanish | wav2vec2-xls-r-300m | E0 | fedavg | 2 | 42 | 514 | 71.01 | 70.8 | 75.75 | 65.85 | 73.15 |
| spanish | wav2vec2-xls-r-300m | E0 | fedavg | 4 | 42 | 514 | 66.15 | 66.32 | 62.31 | 70.33 | 65.75 |
| spanish | wav2vec2-xls-r-300m | E0 | fedavg | 6 | 42 | 514 | 64.59 | 64.84 | 58.96 | 70.73 | 63.45 |
| spanish | wav2vec2-xls-r-300m | E0 | fedocw | 2 | 42 | 514 | 72.76 | 72.51 | 78.36 | 66.67 | 75.0 |
| spanish | wav2vec2-xls-r-300m | E0 | fedprox | 2 | 42 | 514 | 65.37 | 65.27 | 67.54 | 63.01 | 67.04 |
| spanish | wav2vec2-xls-r-300m | E3 | fedavg | 2 | 42 | 514 | 68.87 | 68.56 | 75.75 | 61.38 | 71.73 |
| spanish | wav2vec2-xls-r-300m | E3 | fedprox | 2 | 42 | 514 | 66.34 | 66.01 | 73.88 | 58.13 | 69.6 |
| spanish | whisper-small | E0 | centralized | - | 42 | 514 | 72.57 | 72.96 | 63.81 | 82.11 | 70.81 |
| spanish | whisper-small | E0 | fedavg | 2 | 42 | 514 | 72.37 | 72.24 | 75.37 | 69.11 | 73.99 |
| spanish | whisper-small | E0 | fedavg | 4 | 42 | 514 | 71.6 | 71.36 | 76.87 | 65.85 | 73.84 |
| spanish | whisper-small | E0 | fedavg | 6 | 42 | 514 | 71.79 | 71.7 | 73.88 | 69.51 | 73.2 |
| spanish | whisper-small | E0 | fedocw | 2 | 42 | 514 | 72.37 | 72.39 | 72.01 | 72.76 | 73.11 |
| spanish | whisper-small | E0 | fedprox | 2 | 42 | 514 | 73.35 | 73.14 | 77.99 | 68.29 | 75.32 |
| spanish | whisper-small | E3 | fedavg | 2 | 42 | 514 | 72.96 | 72.83 | 75.75 | 69.92 | 74.5 |
| spanish | whisper-small | E3 | fedprox | 2 | 42 | 514 | 72.37 | 72.36 | 72.76 | 71.95 | 73.31 |
