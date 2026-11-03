# SPARC-4 norm: the same models on 5 data sets

- SPARC-4 beats its fair peer (the standard spiking net of the same shape) on 5 of 5 data sets, by +5.1 points on average (from +1.0 to +15.3).
- SPARC-3 beats its fair peer (the standard spiking net of the same shape) on 5 of 5 data sets, by +2.2 points on average (from +1.2 to +3.4).
- The wide layout (SPARC-4 over SPARC-3) changes accuracy by +7.5 points on average, and helps on 5 of 5 data sets.
- Best spiking model overall: SPARC-4 (average place 5.4 of 10).

| Model | MNIST | Fashion | KMNIST | Organs (CT) | CIFAR-10 | Average | Avg place |
|---|---|---|---|---|---|---|---|
| SPARC-4 | 93.0% ±0.3 | 82.3% ±0.5 | 87.7% ±0.6 | 78.1% ±1.0 | 27.7% ±2.2 | 73.8% | 5.4 |
| SPARC-3 | 89.5% ±0.5 | 77.4% ±4.0 | 77.9% ±0.4 | 62.8% ±1.2 | 23.7% ±0.3 | 66.3% | 7.8 |
| SPARC-2 | 84.9% ±0.9 | 73.5% ±3.6 | 73.7% ±2.6 | 55.4% ±0.8 | 19.4% ±1.5 | 61.4% | 9.8 |
| Standard spiking net, 121-36 | 92.0% ±1.1 | 80.1% ±1.5 | 86.5% ±0.7 | 72.5% ±2.2 | 12.5% ±4.4 | 68.7% | 7.0 |
| Standard spiking net | 88.3% ±1.2 | 74.9% ±2.1 | 76.8% ±1.4 | 59.3% ±1.4 | 20.8% ±0.9 | 64.0% | 8.8 |
| Dense, 121-36 | 96.1% ±0.4 | 87.3% ±0.4 | 93.6% ±0.3 | 91.7% ±0.6 | 41.6% ±0.7 | 82.1% | 2.0 |
| Dense, SPARC layout | 94.4% ±0.5 | 85.9% ±0.3 | 89.5% ±0.5 | 81.9% ±0.9 | 36.9% ±0.8 | 77.7% | 4.0 |
| Logistic regression | 91.7% ±0.1 | 84.5% ±0.4 | 81.5% ±0.5 | 70.7% ±0.3 | 28.2% ±1.3 | 71.3% | 6.2 |
| Dense 784-128-10 | 96.4% ±0.3 | 87.2% ±0.5 | 93.9% ±0.7 | 91.6% ±0.5 | 41.0% ±0.9 | 82.0% | 2.2 |
| Small CNN | 97.9% ±0.1 | 86.6% ±0.6 | 96.5% ±0.3 | 86.9% ±1.3 | 49.4% ±0.3 | 83.5% | 1.8 |
