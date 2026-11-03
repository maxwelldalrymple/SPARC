# SPARC-dev-8 against the standard models

- SPARC-dev-8 averages 76.5% over 12 data sets: 10 of 15 models (average place on a data set 9.5). Best overall: Gradient-boosted trees, 83.4%.
- SPARC-dev-8 vs SPARC-dev-7: -0.47 points on average; clearly better on 0, clearly worse on 0, level (inside seed noise) on 12.
- SPARC-dev-8 vs SPARC-dev-6: -0.59 points on average; clearly better on 0, clearly worse on 3, level (inside seed noise) on 9.
- Against the standard spiking net of the same shape: +7.74 points; SPARC-dev-8 clearly better on 6 data sets, clearly worse on 0, level on 6.
- Against the same neurons frozen (what movement and rewiring add): -0.08 points; SPARC-dev-8 clearly better on 0 data sets, clearly worse on 1, level on 11.
- Against an ordinary dense net of the same shape: -3.10 points; SPARC-dev-8 clearly better on 0 data sets, clearly worse on 7, level on 5.
- Best spiking model: SPARC-dev-6.
- Speed (MNIST, each alone): SPARC-dev-8 trains in 4.8 s, the dense net of its shape in 1.4 s (3.4× longer); it predicts in 0.012 ms per image against 0.0003 ms.

## Accuracy (%)

| Model | MNIST | Fashion | KMNIST | Letters | SVHN | CIFAR-10 | Organs A | Organs C | Retina | Blood | Skin | Pneumonia | Average | Avg place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gradient-boosted trees | 97.2 | **89.8** | 94.8 | 85.5 | 71.1 | **46.6** | **97.0** | **92.1** | 75.9 | **87.6** | **70.3** | 92.3 | **83.4** | 2.0 |
| Random forest | 96.4 | 87.6 | 93.7 | 85.4 | 69.9 | 41.4 | 95.2 | 89.3 | 73.0 | 82.8 | 70.0 | 92.1 | **81.4** | 3.8 |
| Small CNN (LeNet) | **98.2** | 85.1 | 95.8 | **88.0** | **81.9** | 46.0 | 84.0 | 81.0 | 76.3 | 76.4 | 67.2 | 91.3 | **80.9** | 4.7 |
| Dense, 121-36 (SPARC's shape) | 96.4 | 87.4 | 93.6 | 84.7 | 72.6 | 41.3 | 89.8 | 81.8 | 70.2 | 76.1 | 69.0 | **92.7** | **79.6** | 4.2 |
| Dense, 784-128 | 96.5 | 87.2 | 93.8 | 84.7 | 72.3 | 42.1 | 90.0 | 81.5 | 69.2 | 76.2 | 69.0 | 92.6 | **79.6** | 4.2 |
| GRU reading rows | 95.5 | 84.7 | 93.4 | 84.2 | 72.8 | 38.8 | 81.8 | 79.6 | 73.0 | 70.9 | 67.1 | 90.4 | **77.7** | 8.2 |
| SPARC-dev-6 | 95.4 | 86.1 | 91.8 | 77.2 | 66.2 | 35.2 | 89.1 | 80.6 | 68.6 | 76.1 | 66.9 | 92.2 | **77.1** | 8.0 |
| SPARC-dev-7 | 95.6 | 86.4 | 91.8 | 77.5 | 66.2 | 36.9 | 88.3 | 78.6 | 68.2 | 74.9 | 67.3 | 92.2 | **77.0** | 7.9 |
| SPARC-dev-8 frozen (no physics, no rewiring) | 95.2 | 87.1 | 91.1 | 77.0 | 65.1 | 37.1 | 87.2 | 79.0 | 68.1 | 74.0 | 66.9 | 91.7 | **76.6** | 9.3 |
| SPARC-dev-8 | 95.3 | 86.6 | 91.6 | 77.7 | 64.1 | 36.2 | 87.4 | 79.4 | 68.0 | 73.7 | 66.8 | 91.6 | **76.5** | 9.5 |
| Tiny depthwise CNN | 94.9 | 82.4 | 87.2 | 75.8 | 47.3 | 45.2 | 83.8 | 81.6 | **77.5** | 75.4 | 68.2 | 87.8 | **75.6** | 9.2 |
| 5 nearest neighbours | 96.7 | 84.4 | **96.0** | 83.3 | 49.5 | 29.5 | 94.5 | 77.5 | 60.2 | 71.9 | 67.0 | 91.4 | **75.2** | 8.9 |
| Standard spiking net, 121-36 | 94.3 | 83.3 | 89.0 | 76.1 | 18.8 | 13.6 | 81.8 | 76.4 | 60.0 | 73.2 | 67.5 | 91.6 | **68.8** | 12.0 |
| Logistic regression | 91.3 | 84.6 | 81.6 | 70.6 | 22.8 | 30.3 | 70.2 | 69.5 | 58.2 | 65.9 | 58.7 | 88.5 | **66.0** | 13.6 |
| Linear SVM | 90.8 | 84.4 | 80.7 | 67.8 | 22.1 | 29.4 | 69.0 | 68.2 | 58.1 | 66.1 | 57.1 | 89.7 | **65.3** | 14.3 |

## Speed and size (MNIST, each model alone)

| Model | Training (s) | ms per training image | ms per prediction | Looks per image | Training ms per look | Prediction ms per look | Neurons | Learned values | Work per image | Training vs dev-8 | Prediction vs dev-8 | Size vs dev-8 | Work vs dev-8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPARC-dev-8 | 4.8 | 0.040 | 0.012 | 30 | 0.0013 | 0.0004 | 167 | 96,312 | 97,369 | 1× | 1× | 1× | 1× |
| SPARC-dev-7 | 6.4 | 0.053 | 0.011 | 30 | 0.0018 | 0.0004 | 167 | 96,303 | 97,033 | 1.3× | 0.97× | 1× | 1× |
| SPARC-dev-6 | 12.3 | 0.103 | 0.020 | 60 | 0.0017 | 0.0003 | 167 | 96,302 | 98,829 | 2.6× | 1.7× | 1× | 1× |
| SPARC-dev-8 frozen (no physics, no rewiring) | 3.9 | 0.032 | 0.011 | 30 | 0.0011 | 0.0004 | 167 | 96,276 | 97,209 | 0.81× | 0.98× | 1× | 1× |
| Standard spiking net, 121-36 | 9.7 | 0.081 | 0.025 | 30 | 0.0027 | 0.0008 | 167 | 99,914 | 136,447 | 2× | 2.2× | 1× | 1.4× |
| Dense, 121-36 (SPARC's shape) | 1.4 | 0.012 | 0.0003 | 1 | 0.012 | 0.0003 | 167 | 99,747 | 99,580 | 0.29× | 0.026× | 1× | 1× |
| Dense, 784-128 | 1.3 | 0.011 | 0.0003 | 1 | 0.011 | 0.0003 | 138 | 101,770 | 101,632 | 0.27× | 0.026× | 1.1× | 1× |
| Logistic regression | 0.5 | 0.0042 | 0.0002 | 1 | 0.0042 | 0.0002 | 10 | 7,850 | 7,840 | 0.1× | 0.017× | 0.082× | 0.081× |
| Linear SVM | 0.4 | 0.0034 | 0.0003 | 1 | 0.0034 | 0.0003 | 10 | 7,850 | 7,840 | 0.083× | 0.026× | 0.082× | 0.081× |
| Small CNN (LeNet) | 17.7 | 0.147 | 0.018 | 1 | 0.147 | 0.018 | 5,706 | 20,522 | 337,024 | 3.7× | 1.5× | 0.21× | 3.5× |
| Tiny depthwise CNN | 270.0 | 2.25 | 0.043 | 1 | 2.25 | 0.043 | 26,666 | 4,170 | 356,576 | 56× | 3.7× | 0.043× | 3.7× |
| GRU reading rows | 10.2 | 0.085 | 0.016 | 1 | 0.085 | 0.016 | 106 | 37,258 | 1,000,896 | 2.1× | 1.3× | 0.39× | 10× |
| 5 nearest neighbours | 0.0 | 0.0000 | 0.093 | 1 | 0.0000 | 0.093 | – | 31,360,000 | 31,360,000 | 0× | 8× | 326× | 322× |
| Random forest | 3.6 | 0.091 | 0.013 | 1 | 0.091 | 0.013 | – | 722,190 | 3,184 | 0.75× | 1.1× | 7.5× | 0.033× |
| Gradient-boosted trees | 70.4 | 1.76 | 0.044 | 1 | 1.76 | 0.044 | – | 61,000 | 10,323 | 15× | 3.7× | 0.63× | 0.11× |

## Notes

- Accuracy: held-out images never trained on (the last 2,000 of each set); 3 epochs; 3 seeds per model and set (seven data sets ran at once, one core each, to finish within the hour).
- Data sets with fewer than 42,000 images use all they have: Blood 17,092, Skin 10,015, Organs C 23,583, Pneumonia 5,856 (so 3,856 to learn from). Colour sets are turned grayscale; every image is 28 × 28.
- ✓ / ✗: SPARC-dev-8 clearly better / worse than that version on that set (seed-by-seed, beyond the noise between seeds); no mark = level.
- Speed and size: MNIST, seed 1, each model alone. Every model gets 4 threads (SPARC's compiled ticks use the 6 performance cores); k-nearest neighbours learns nothing (all its time is in predicting). Gradient boosting is deterministic, so one fit serves every seed.
- Looks per image: a spiking net runs its whole network once per 1 ms tick, 30 (or 60) times per image; every other model looks once. Per look = the time divided by that, the cost of one pass of the network.
- Work per image: multiply-adds for ordinary nets; for SPARC, synaptic operations (each spike times the connections it travels down) plus the image's input weights; for k-nearest neighbours the distance sums; for trees, the comparisons down every tree. Learned values for trees = tree nodes; for k-nearest neighbours, the stored training pixels.
