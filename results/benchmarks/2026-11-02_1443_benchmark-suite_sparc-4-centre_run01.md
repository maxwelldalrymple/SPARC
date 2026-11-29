# SPARC-4 centre: the same models on 5 data sets

- SPARC-4 beats its fair peer (the standard spiking net of the same shape) on 5 of 5 data sets, by +4.7 points on average (from +0.6 to +18.1).
- SPARC-3 beats its fair peer (the standard spiking net of the same shape) on 2 of 5 data sets, by +0.5 points on average (from -0.9 to +2.6).
- The wide layout (SPARC-4 over SPARC-3) changes accuracy by +7.3 points on average, and helps on 5 of 5 data sets.
- Best spiking model overall: SPARC-4 (average place 4.4 of 10).

| Model | MNIST | Fashion | KMNIST | Organs (CT) | CIFAR-10 | Average | Avg place |
|---|---|---|---|---|---|---|---|
| SPARC-4 | 94.9% ±0.4 | 84.6% ±0.4 | 90.2% ±0.6 | 83.9% ±1.0 | 31.7% ±1.9 | 77.0% | 4.4 |
| SPARC-3 | 90.7% ±0.2 | 80.8% ±1.7 | 80.9% ±1.4 | 69.2% ±0.4 | 27.2% ±1.1 | 69.7% | 8.4 |
| SPARC-2 | 88.2% ±1.6 | 76.7% ±0.7 | 77.1% ±1.6 | 60.2% ±3.0 | 19.9% ±1.1 | 64.4% | 9.8 |
| Standard spiking net, 121-36 | 94.3% ±0.4 | 83.3% ±0.6 | 89.0% ±0.6 | 81.8% ±0.7 | 13.6% ±4.3 | 72.4% | 6.6 |
| Standard spiking net | 91.0% ±0.3 | 78.9% ±0.7 | 81.3% ±1.7 | 70.1% ±1.6 | 24.6% ±2.8 | 69.2% | 8.2 |
| Dense, 121-36 | 96.4% ±0.3 | 87.4% ±0.1 | 93.6% ±0.2 | 89.8% ±0.5 | 41.5% ±0.2 | 81.7% | 2.4 |
| Dense, SPARC layout | 94.0% ±0.6 | 85.9% ±0.6 | 89.2% ±0.4 | 80.0% ±0.9 | 35.4% ±0.8 | 76.9% | 4.8 |
| Logistic regression | 91.3% ±0.1 | 84.6% ±0.3 | 81.6% ±0.0 | 70.2% ±0.2 | 30.3% ±0.7 | 71.6% | 6.6 |
| Dense 784-128-10 | 96.5% ±0.3 | 87.2% ±0.4 | 93.8% ±0.4 | 90.0% ±0.4 | 42.1% ±0.4 | 81.9% | 1.8 |
| Small CNN | 98.2% ±0.2 | 85.1% ±0.8 | 95.8% ±0.2 | 84.0% ±0.9 | 46.0% ±0.9 | 81.8% | 2.0 |
