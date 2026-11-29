# SPARC-6 edges: the same models on 5 data sets

- Best spiking model overall: SPARC-6 (average place 4.6 of 7).

| Model | MNIST | Fashion | KMNIST | Organs (CT) | CIFAR-10 | Average | Avg place |
|---|---|---|---|---|---|---|---|
| SPARC-6 | 95.7% ±0.7 | 86.1% ±0.3 | 91.9% ±0.6 | 88.7% ±0.8 | 35.1% ±0.8 | 79.5% | 4.6 |
| SPARC-6, personal space 150 | 95.5% ±0.5 | 86.3% ±0.6 | 91.9% ±0.6 | 88.4% ±0.7 | 35.9% ±0.9 | 79.6% | 3.4 |
| SPARC-6, personal space 90 | 95.8% ±0.3 | 86.4% ±0.4 | 91.9% ±0.4 | 88.8% ±1.1 | 35.2% ±0.7 | 79.6% | 3.0 |
| SPARC-6, half the connection pull kept | 95.5% ±0.4 | 86.2% ±0.9 | 92.1% ±0.5 | 88.3% ±0.8 | 35.8% ±1.4 | 79.6% | 4.2 |
| SPARC-6, connections within layers | 95.5% ±0.2 | 86.4% ±0.4 | 91.1% ±0.7 | 88.0% ±1.2 | 34.4% ±1.5 | 79.1% | 5.6 |
| SPARC-6, within-layer links + pull | 95.5% ±0.5 | 86.2% ±0.5 | 91.1% ±0.6 | 87.7% ±1.2 | 34.2% ±1.0 | 78.9% | 6.2 |
| Dense, 121-36 | 96.3% ±0.3 | 87.4% ±0.2 | 93.5% ±0.3 | 89.9% ±0.4 | 41.7% ±0.3 | 81.8% | 1.0 |
