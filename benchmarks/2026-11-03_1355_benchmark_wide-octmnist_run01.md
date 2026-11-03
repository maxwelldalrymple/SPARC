# Benchmark: wide-octmnist vs basic networks (2026-11-03 13:55)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn-dw | tiny depthwise-separable convolutional net (MobileNet-style, 16-32-64 channels, batch norm) | **77.5%** ± 2.2 | 75.0% / 78.8% / 78.8% | 0.618 | 3,780 | 356,192 | 0.416 | 20.50 | 218 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **76.3%** ± 1.2 | 75.0% / 76.8% / 77.1% | 0.646 | 20,132 | 336,640 | 0.090 | 3.79 | 227 |
| boosted | gradient-boosted trees: 100 rounds, each tree fixing the last ones' mistakes (scikit-learn; deterministic, so one fit serves every seed) | **75.9%** ± 0.0 | 75.9% / 75.9% / 75.9% | 0.681 | 24,400 | 4,675 | 1.109 | 3.11 | 16,246 |
| gru-rows | recurrent net (GRU, 96 units) reading the image one row at a time, top to bottom | **73.0%** ± 0.9 | 72.0% / 73.1% / 73.9% | 0.729 | 36,676 | 1,000,320 | 0.075 | 1.99 | 73 |
| forest | random forest: 100 decision trees, each from a random sample of images (scikit-learn) | **73.0%** ± 0.2 | 73.2% / 72.8% / 72.9% | 0.813 | 1,131,848 | 4,868 | 1.295 | 0.06 | 14,989 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **70.2%** ± 0.2 | 70.3% / 70.0% / 70.2% | 0.804 | 99,525 | 99,364 | 0.007 | 0.70 | 706 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **69.2%** ± 0.7 | 68.5% / 69.5% / 69.8% | 0.822 | 100,996 | 100,864 | 0.006 | 0.69 | 687 |
| sparc-6 | SPARC-dev-6: SPARC-dev-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **68.6%** ± 0.4 | 68.2% / 69.0% / 68.5% | 0.859 | 96,227 | 98,633 | 0.233 | 0.71 | 695 |
| sparc-7 | SPARC-dev-7: SPARC-dev-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **68.2%** ± 0.4 | 67.9% / 68.0% / 68.7% | 0.853 | 96,232 | 96,762 | 0.123 | 0.71 | 705 |
| s8-static | SPARC-dev-8 neurons and wiring, frozen in place, no rewiring (what physics and rewiring add) | **68.1%** ± 0.8 | 68.0% / 68.9% / 67.2% | 0.858 | 96,202 | 96,975 | 0.101 | 0.71 | 702 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **68.0%** ± 1.2 | 67.8% / 69.2% / 66.8% | 0.857 | 96,237 | 97,088 | 0.114 | 0.71 | 700 |
| knn | 5 nearest neighbours by pixel distance (no learning: remembers every training image) | **60.2%** ± 0.0 | 60.2% / 60.2% / 60.2% | 1.841 | 31,360,000 | 31,360,000 | 0.000 | 0.00 | 2 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-dev-3-w2) | **60.0%** ± 1.7 | 62.0% / 59.3% / 58.8% | 1.034 | 99,686 | 137,353 | 0.075 | 0.60 | 437 |
| logistic | one dense layer 784 -> 10 (the floor) | **58.2%** ± 0.5 | 57.7% / 58.6% / 58.2% | 1.116 | 3,140 | 3,136 | 0.003 | 18.52 | 18,548 |
| svm-linear | linear support vector machine (one hinge-loss layer 784 -> classes) | **58.1%** ± 0.3 | 58.1% / 58.4% / 57.8% | 1.123 | 3,140 | 3,136 | 0.003 | 18.49 | 18,516 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn-dw | 70.3% | 69.0% | 77.5% |
| cnn | 69.3% | 73.3% | 76.3% |
| boosted | 75.9% | 75.9% | 75.9% |
| gru-rows | 64.4% | 68.2% | 73.0% |
| forest | 73.0% | 73.0% | 73.0% |
| mlp-w2 | 62.8% | 67.6% | 70.2% |
| mlp-128 | 62.4% | 65.9% | 69.2% |
| sparc-6 | 62.4% | 65.3% | 68.6% |
| sparc-7 | 61.5% | 65.3% | 68.2% |
| s8-static | 61.2% | 64.5% | 68.1% |
| sparc-8 | 61.1% | 64.6% | 68.0% |
| knn | 60.2% | 60.2% | 60.2% |
| snn-w2 | 53.9% | 58.0% | 60.0% |
| logistic | 56.0% | 57.4% | 58.2% |
| svm-linear | 56.6% | 57.8% | 58.1% |
