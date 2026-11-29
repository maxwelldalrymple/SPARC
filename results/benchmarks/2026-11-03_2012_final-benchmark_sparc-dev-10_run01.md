# SPARC-dev-10: final benchmark

- SPARC-dev-10 averages 76.2% on the official test images of 12 data sets: placed 8 of 12 models (average place 7.2). Best overall: Small CNN (LeNet), 82.4%.
- Against the ordinary dense net of the same shape (121-36, the same neurons): -1.76 points on average; SPARC-dev-10 clearly better on 0 data sets, clearly worse on 5, level (inside the noise between seeds) on 7.
- Against the standard spiking net of the same shape: +3.26 points on average; SPARC-dev-10 clearly better on 2 data sets, clearly worse on 1, level (inside the noise between seeds) on 9.
- Against SPARC-dev-10 with its neurons frozen in place (what movement and rewiring add): -0.16 points on average; SPARC-dev-10 clearly better on 0 data sets, clearly worse on 0, level (inside the noise between seeds) on 12.
- Against the small convolutional net: -6.13 points on average; SPARC-dev-10 clearly better on 0 data sets, clearly worse on 6, level (inside the noise between seeds) on 6.
- Against gradient-boosted trees: -1.80 points on average; SPARC-dev-10 clearly better on 2 data sets, clearly worse on 6, level (inside the noise between seeds) on 4.
- Best spiking model: SPARC-dev-10 frozen (no movement, no rewiring).
- Speed (MNIST, each model alone, trained until it stopped improving): SPARC-dev-10 trained 18 epochs in 54.5 s, the dense net of its shape 10 epochs in 5.4 s; per training image 0.055 vs 0.010 ms (5.6×), per look (SPARC looks at each image 30 times, once per 1 ms tick) 0.0018 ms.

## Test accuracy (%)

| Model | MNIST | Fashion | KMNIST | Letters | SVHN | CIFAR-10 | Organs A | Organs C | Retina | Blood | Skin | Pneumonia | Average | Avg place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Small CNN (LeNet) | **99.1** | 89.3 | **94.0** | **93.4** | **87.1** | **57.8** | 81.4 | 82.8 | **66.9** | 84.3 | 66.9 | 85.5 | **82.4** | 2.8 |
| GRU reading rows | 98.6 | **89.7** | 92.1 | 93.0 | 86.6 | 50.3 | 75.3 | 78.7 | 63.5 | 78.6 | 67.0 | **87.1** | **80.0** | 2.9 |
| Gradient-boosted trees | 97.7 | 89.4 | 87.6 | 84.7 | 70.2 | 45.1 | **82.1** | **84.6** | 56.8 | **85.6** | 69.2 | 83.3 | **78.0** | 4.8 |
| Dense, 121-36 (SPARC's shape) | 97.7 | 88.9 | 89.2 | 90.1 | 83.0 | 45.0 | 71.4 | 74.6 | 61.5 | 78.5 | 69.6 | 86.5 | **78.0** | 4.2 |
| Dense, 784-128 | 97.9 | 89.1 | 89.0 | 89.4 | 83.6 | 44.6 | 71.8 | 74.8 | 60.4 | 78.5 | 69.1 | 86.4 | **77.9** | 4.6 |
| Random forest | 96.9 | 87.5 | 85.5 | 88.4 | 69.9 | 41.2 | 79.2 | 82.9 | 58.1 | 81.1 | **69.7** | 84.2 | **77.1** | 5.9 |
| SPARC-dev-10 frozen (no movement, no rewiring) | 97.5 | 88.3 | 87.0 | 86.6 | 80.3 | 40.8 | 72.1 | 73.4 | 60.4 | 77.0 | 68.3 | 85.0 | **76.4** | 6.6 |
| SPARC-dev-10 | 97.6 | 87.8 | 86.9 | 86.3 | 80.2 | 40.8 | 71.4 | 73.9 | 59.4 | 76.8 | 68.5 | 85.3 | **76.2** | 7.2 |
| Standard spiking net, 121-36 | 96.8 | 86.9 | 86.0 | 87.3 | 65.0 | 25.4 | 71.9 | 73.8 | 53.2 | 76.2 | 67.4 | 85.8 | **73.0** | 8.3 |
| 5 nearest neighbours | 96.8 | 85.4 | 91.0 | 86.5 | 50.4 | 30.7 | 51.1 | 54.4 | 43.5 | 70.0 | 66.8 | 82.2 | **67.4** | 9.8 |
| Logistic regression | 92.4 | 84.3 | 70.1 | 72.4 | 23.5 | 30.3 | 62.8 | 67.2 | 36.9 | 68.5 | 67.1 | 86.5 | **63.5** | 9.8 |
| Linear SVM | 92.2 | 84.1 | 69.3 | 69.5 | 21.7 | 29.1 | 60.2 | 65.5 | 37.0 | 67.5 | 66.9 | 85.8 | **62.4** | 11.0 |

## Speed and size (MNIST, each model alone)

| Model | Epochs | Training (s) | ms per training image | Looks per image | ms per look | ms per prediction | Neurons | Learned values | Work per image | Training vs SPARC-dev-10 | Per image vs SPARC-dev-10 | Prediction vs SPARC-dev-10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPARC-dev-10 | 18 | 54.5 | 0.055 | 30 | 0.0018 | 0.011 | 167 | 97,624 | 99,886 | 1× | 1× | 1× |
| SPARC-dev-10 frozen (no movement, no rewiring) | 12 | 19.5 | 0.030 | 30 | 0.0010 | 0.010 | 167 | 97,535 | 99,102 | 0.36× | 0.54× | 0.97× |
| Standard spiking net, 121-36 | 20 | 85.2 | 0.077 | 30 | 0.0026 | 0.027 | 167 | 99,914 | 139,436 | 1.6× | 1.4× | 2.5× |
| Dense, 121-36 (SPARC's shape) | 10 | 5.4 | 0.0098 | 1 | 0.0098 | 0.0003 | 167 | 99,747 | 99,580 | 0.099× | 0.18× | 0.027× |
| Dense, 784-128 | 11 | 4.9 | 0.0080 | 1 | 0.0080 | 0.0002 | 138 | 101,770 | 101,632 | 0.089× | 0.15× | 0.021× |
| Small CNN (LeNet) | 16 | 101.0 | 0.115 | 1 | 0.115 | 0.015 | 5,706 | 20,522 | 337,024 | 1.9× | 2.1× | 1.4× |
| GRU reading rows | 16 | 70.1 | 0.080 | 1 | 0.080 | 0.014 | 106 | 37,258 | 1,000,896 | 1.3× | 1.4× | 1.4× |
| Logistic regression | 10 | 2.0 | 0.0037 | 1 | 0.0037 | 0.0002 | 10 | 7,850 | 7,840 | 0.037× | 0.067× | 0.017× |
| Linear SVM | 9 | 1.5 | 0.0030 | 1 | 0.0030 | 0.0002 | 10 | 7,850 | 7,840 | 0.027× | 0.054× | 0.017× |
| Gradient-boosted trees | 100 | 81.5 | 1.48 | 1 | 1.48 | 0.062 | – | 61,000 | 10,453 | 1.5× | 27× | 5.8× |
| Random forest | 100 | 4.9 | 0.088 | 1 | 0.088 | 0.0060 | – | 932,442 | 3,385 | 0.089× | 1.6× | 0.56× |
| 5 nearest neighbours | 0 | 0.0 | 0.0000 | 1 | 0.0000 | 0.106 | – | 43,120,000 | 43,120,000 | 0× | 0× | 9.9× |

## Notes

- Every model that learns in epochs: the data set's official training split (validation images set aside), the validation score checked after every epoch, the learning rate halved after 2 epochs without a better score, training stopped after 3 (at most 25 epochs), and the best version scored once on the official test images. Validation: MedMNIST's own validation split; for the others the last 5,000 of a fixed shuffle of the training split. Neural nets: Adam 0.001, batches of 64. SPARC-dev-10: its own settings (batches of 256, rate 0.006), the same stopping rule instead of its 9-epoch cooling schedule.
- Random forest: 100 trees. Gradient boosting: up to 100 rounds, stopping when its own validation share (10% of the training images) stops improving; deterministic, one fit. Nearest neighbours: nothing to learn, one run. Seeds: 3 per model and data set (CNN and GRU: 2, to fit the time).
- Test sets: MNIST, Fashion, KMNIST, Letters (EMNIST letters), SVHN, CIFAR-10 and the MedMNIST sets' official test splits (MNIST: the original 60,000 / 10,000; the earlier runs used Kaggle's 42,000). Colour sets are grayscale; every image 28 × 28; every model sees the same inputs (pixels centred on the training mean).
- ✓ / ✗: SPARC-dev-10 clearly better / worse on that data set (seed by seed, beyond the noise between seeds).
- Speed table: MNIST, seed 1, each model alone with 4 threads (SPARC's compiled ticks use the 6 performance cores), trained until it stopped improving. Looks per image: a spiking net runs its whole network once per 1 ms tick; every other model looks once. Work per image: multiply-adds for ordinary nets; for spiking nets synaptic operations (each spike times its connections) plus the image's input weights; trees: comparisons down every tree; nearest neighbours: the distance sums. Learned values for trees = tree nodes; for nearest neighbours, the stored training pixels.
