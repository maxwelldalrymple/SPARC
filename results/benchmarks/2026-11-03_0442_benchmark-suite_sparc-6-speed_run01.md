# SPARC-6 speed: the same models on 5 data sets

- Best spiking model overall: SPARC-6 (average place 3.6 of 5).

| Model | MNIST | Fashion | KMNIST | Organs (CT) | CIFAR-10 | Average | Avg place | Training time | Speed |
|---|---|---|---|---|---|---|---|---|---|
| SPARC-6 | 95.7% ±0.7 | 86.1% ±0.3 | 91.9% ±0.6 | 88.7% ±0.8 | 35.1% ±0.8 | 79.5% | 3.6 | 55.3 s | 1.0x |
| SPARC-6, batch 128 | 95.4% ±0.4 | 86.4% ±0.9 | 91.4% ±0.4 | 87.9% ±1.6 | 35.1% ±1.0 | 79.2% | 4.6 | 37.4 s | 1.5x |
| SPARC-6, 30 ms per image | 95.8% ±0.2 | 86.9% ±0.7 | 92.0% ±0.4 | 88.5% ±1.1 | 36.6% ±0.8 | 80.0% | 2.6 | 33.5 s | 1.6x |
| SPARC-6, batch 128 + 30 ms | 95.4% ±0.4 | 86.9% ±0.7 | 91.7% ±0.4 | 88.1% ±1.1 | 36.6% ±0.6 | 79.7% | 3.2 | 20.8 s | 2.7x |
| Dense, 121-36 | 96.3% ±0.3 | 87.4% ±0.2 | 93.5% ±0.3 | 89.9% ±0.4 | 41.7% ±0.3 | 81.8% | 1.0 | 1.4 s | 40.2x |
