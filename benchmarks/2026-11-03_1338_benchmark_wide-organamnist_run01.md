# Benchmark: wide-organamnist vs basic networks (2026-11-03 13:38)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| boosted | gradient-boosted trees: 100 rounds, each tree fixing the last ones' mistakes (scikit-learn; deterministic, so one fit serves every seed) | **97.0%** ± 0.0 | 97.0% / 97.0% / 97.0% | 0.112 | 67,100 | 10,920 | 4.482 | 1.45 | 8,883 |
| forest | random forest: 100 decision trees, each from a random sample of images (scikit-learn) | **95.2%** ± 0.2 | 95.2% / 95.3% / 94.9% | 0.440 | 723,691 | 3,346 | 1.532 | 0.13 | 28,437 |
| knn | 5 nearest neighbours by pixel distance (no learning: remembers every training image) | **94.5%** ± 0.0 | 94.5% / 94.5% / 94.5% | 0.163 | 31,360,000 | 31,360,000 | 0.000 | 0.00 | 3 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **90.0%** ± 0.4 | 90.4% / 89.6% / 90.1% | 0.325 | 101,899 | 101,760 | 0.008 | 0.88 | 885 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **89.8%** ± 0.5 | 90.0% / 89.2% / 90.2% | 0.315 | 99,784 | 99,616 | 0.010 | 0.90 | 902 |
| sparc-6 | SPARC-dev-6: SPARC-dev-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **89.1%** ± 0.3 | 89.0% / 89.5% / 88.8% | 0.355 | 96,311 | 99,522 | 0.364 | 0.93 | 896 |
| sparc-7 | SPARC-dev-7: SPARC-dev-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **88.3%** ± 0.3 | 88.0% / 88.2% / 88.6% | 0.386 | 96,313 | 97,284 | 0.177 | 0.92 | 908 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **87.4%** ± 0.5 | 87.8% / 87.3% / 87.0% | 0.410 | 96,333 | 97,657 | 0.161 | 0.91 | 895 |
| s8-static | SPARC-dev-8 neurons and wiring, frozen in place, no rewiring (what physics and rewiring add) | **87.2%** ± 2.0 | 89.3% / 85.5% / 86.8% | 0.411 | 96,275 | 97,413 | 0.164 | 0.91 | 895 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **84.0%** ± 0.9 | 84.8% / 84.2% / 83.0% | 0.470 | 20,587 | 337,088 | 0.111 | 4.08 | 249 |
| cnn-dw | tiny depthwise-separable convolutional net (MobileNet-style, 16-32-64 channels, batch norm) | **83.8%** ± 2.3 | 81.2% / 84.5% / 85.7% | 0.470 | 4,235 | 356,640 | 0.518 | 19.78 | 235 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-dev-3-w2) | **81.8%** ± 0.7 | 82.1% / 82.3% / 81.0% | 0.561 | 99,952 | 140,572 | 0.100 | 0.82 | 582 |
| gru-rows | recurrent net (GRU, 96 units) reading the image one row at a time, top to bottom | **81.8%** ± 0.4 | 81.3% / 82.0% / 81.9% | 0.530 | 37,355 | 1,000,992 | 0.102 | 2.19 | 82 |
| logistic | one dense layer 784 -> 10 (the floor) | **70.2%** ± 0.2 | 70.3% / 70.3% / 70.0% | 0.920 | 8,635 | 8,624 | 0.004 | 8.13 | 8,142 |
| svm-linear | linear support vector machine (one hinge-loss layer 784 -> classes) | **69.0%** ± 0.7 | 68.4% / 69.0% / 69.8% | 1.097 | 8,635 | 8,624 | 0.004 | 8.00 | 8,007 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| boosted | 97.0% | 97.0% | 97.0% |
| forest | 95.2% | 95.2% | 95.2% |
| knn | 94.5% | 94.5% | 94.5% |
| mlp-128 | 81.1% | 87.4% | 90.0% |
| mlp-w2 | 80.3% | 87.1% | 89.8% |
| sparc-6 | 81.6% | 86.7% | 89.1% |
| sparc-7 | 78.3% | 85.1% | 88.3% |
| sparc-8 | 77.5% | 84.0% | 87.4% |
| s8-static | 77.4% | 84.5% | 87.2% |
| cnn | 72.0% | 80.6% | 84.0% |
| cnn-dw | 74.4% | 80.8% | 83.8% |
| snn-w2 | 76.4% | 79.0% | 81.8% |
| gru-rows | 71.8% | 77.3% | 81.8% |
| logistic | 67.4% | 69.5% | 70.2% |
| svm-linear | 66.7% | 68.5% | 69.0% |
