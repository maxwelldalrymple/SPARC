# SPARC-7 speed: the same models on 5 data sets

- Best spiking model overall: SPARC-7 (average place 1.6 of 4).

| Model | MNIST | Fashion | KMNIST | Organs (CT) | CIFAR-10 | Average | Avg place | Training time | Speed |
|---|---|---|---|---|---|---|---|---|---|
| SPARC-7 | 95.4% ±0.3 | 86.6% ±0.6 | 91.8% ±0.3 | 87.9% ±1.5 | 36.5% ±0.4 | 79.6% | 1.6 | 11.6 s | 1.0x |
| SPARC-7, 20 ms per image | 95.5% ±0.2 | 86.8% ±0.4 | 91.4% ±0.4 | 86.5% ±1.5 | 36.6% ±0.9 | 79.3% | 1.4 | 9.5 s | 1.2x |
| SPARC-7, batch 256 | 94.7% ±0.3 | 86.4% ±0.7 | 91.1% ±0.3 | 84.7% ±2.6 | 35.2% ±0.8 | 78.5% | 3.0 | 8.9 s | 1.3x |
| SPARC-7, 20 ms + batch 256 | 94.7% ±0.3 | 86.2% ±0.3 | 90.5% ±0.6 | 83.1% ±2.2 | 35.0% ±1.4 | 77.9% | 4.0 | 6.9 s | 1.7x |
