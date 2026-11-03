# SPARC-4: the same models on 5 data sets

- SPARC-4 beats its fair peer (the standard spiking net of the same shape) on 5 of 5 data sets, by +9.9 points on average (from +0.4 to +35.6).
- SPARC-3 beats its fair peer (the standard spiking net of the same shape) on 5 of 5 data sets, by +4.2 points on average (from +0.6 to +11.3).
- The wide layout (SPARC-4 over SPARC-3) changes accuracy by +6.4 points on average, and helps on 5 of 5 data sets.
- Best spiking model overall: SPARC-4 (average place 5.2 of 10).

| Model | MNIST | Fashion | KMNIST | Organs (CT) | CIFAR-10 | Average | Avg place |
|---|---|---|---|---|---|---|---|
| SPARC-4 | 94.5% ±0.1 | 82.1% ±2.4 | 89.3% ±0.2 | 60.3% ±7.0 | 18.7% ±1.3 | 69.0% | 5.2 |
| SPARC-3 | 90.8% ±0.4 | 78.7% ±2.3 | 80.8% ±1.1 | 50.8% ±6.2 | 12.1% ±2.3 | 62.6% | 7.6 |
| SPARC-2 | 86.8% ±3.7 | 72.4% ±1.5 | 73.4% ±1.6 | 33.8% ±9.5 | 12.9% ±1.4 | 55.9% | 9.2 |
| Standard spiking net, 121-36 | 93.8% ±0.2 | 78.0% ±1.4 | 88.9% ±0.5 | 24.6% ±11.8 | 9.9% ±0.0 | 59.1% | 7.4 |
| Standard spiking net | 90.1% ±0.7 | 74.7% ±3.2 | 77.8% ±0.3 | 39.5% ±3.6 | 9.9% ±0.0 | 58.4% | 9.0 |
| Dense, 121-36 | 95.7% ±0.3 | 86.3% ±0.1 | 92.6% ±0.5 | 77.7% ±1.4 | 32.8% ±0.3 | 77.0% | 2.0 |
| Dense, SPARC layout | 92.0% ±0.9 | 83.5% ±1.1 | 87.2% ±0.9 | 66.6% ±1.4 | 27.6% ±1.1 | 71.4% | 5.2 |
| Logistic regression | 91.4% ±0.2 | 84.5% ±0.2 | 81.5% ±0.4 | 67.2% ±0.0 | 25.8% ±1.3 | 70.1% | 5.4 |
| Dense 784-128-10 | 95.7% ±0.2 | 86.3% ±0.4 | 92.4% ±0.4 | 77.3% ±0.8 | 32.1% ±1.0 | 76.8% | 2.6 |
| Small CNN | 97.8% ±0.4 | 85.0% ±1.0 | 95.2% ±0.6 | 81.6% ±1.4 | 42.8% ±1.3 | 80.5% | 1.4 |
