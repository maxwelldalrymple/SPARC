# SPARC-5: the same models on 5 data sets

- SPARC-5 beats its fair peer (the standard spiking net of the same shape) on 3 of 5 data sets, by +3.3 points on average (from -0.2 to +15.0).
- SPARC-4 beats its fair peer (the standard spiking net of the same shape) on 2 of 5 data sets, by +2.8 points on average (from -0.7 to +14.5).
- Best spiking model overall: SPARC-5 (average place 3.8 of 7).

| Model | MNIST | Fashion | KMNIST | Organs (CT) | CIFAR-10 | Average | Avg place |
|---|---|---|---|---|---|---|---|
| SPARC-5 | 96.2% ±0.2 | 88.3% ±0.3 | 93.1% ±0.5 | 93.4% ±0.5 | 37.8% ±0.5 | 81.7% | 3.8 |
| SPARC-4 | 96.1% ±0.1 | 88.1% ±0.2 | 92.6% ±0.7 | 92.4% ±0.7 | 37.3% ±0.2 | 81.3% | 5.2 |
| Standard spiking net, 121-36 | 96.4% ±0.1 | 87.5% ±0.3 | 93.3% ±0.3 | 92.5% ±0.6 | 22.8% ±4.5 | 78.5% | 4.8 |
| Dense, 121-36 | 96.9% ±0.3 | 88.6% ±0.2 | 95.0% ±0.2 | 93.7% ±0.5 | 44.3% ±0.3 | 83.7% | 1.8 |
| Logistic regression | 91.3% ±0.1 | 85.0% ±0.2 | 82.0% ±0.2 | 71.2% ±0.0 | 30.9% ±0.4 | 72.1% | 6.8 |
| Dense 784-128-10 | 97.1% ±0.2 | 88.4% ±0.1 | 95.0% ±0.6 | 93.2% ±0.1 | 44.0% ±0.4 | 83.6% | 2.6 |
| Small CNN | 98.6% ±0.1 | 87.4% ±0.1 | 97.1% ±0.3 | 89.8% ±0.5 | 49.8% ±1.0 | 84.5% | 3.0 |
