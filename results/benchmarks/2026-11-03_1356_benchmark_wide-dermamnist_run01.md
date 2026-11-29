# Benchmark: wide-dermamnist vs basic networks (2026-11-03 13:56)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| boosted | gradient-boosted trees: 100 rounds, each tree fixing the last ones' mistakes (scikit-learn; deterministic, so one fit serves every seed) | **70.3%** ± 0.0 | 70.3% / 70.3% / 70.3% | 1.089 | 42,700 | 9,940 | 4.328 | 1.65 | 7,077 |
| forest | random forest: 100 decision trees, each from a random sample of images (scikit-learn) | **70.0%** ± 0.1 | 70.0% / 70.0% / 70.0% | 0.918 | 245,170 | 4,361 | 1.531 | 0.29 | 16,051 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **69.0%** ± 0.2 | 68.8% / 69.0% / 69.2% | 0.955 | 99,636 | 99,472 | 0.009 | 0.69 | 694 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **69.0%** ± 0.1 | 69.1% / 68.9% / 69.0% | 0.952 | 101,383 | 101,248 | 0.006 | 0.68 | 681 |
| cnn-dw | tiny depthwise-separable convolutional net (MobileNet-style, 16-32-64 channels, batch norm) | **68.2%** ± 0.8 | 69.1% / 67.8% / 67.8% | 0.959 | 3,975 | 356,384 | 0.459 | 17.16 | 191 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-dev-3-w2) | **67.5%** ± 0.6 | 67.2% / 67.1% / 68.2% | 1.063 | 99,800 | 133,105 | 0.088 | 0.68 | 507 |
| sparc-7 | SPARC-dev-7: SPARC-dev-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **67.3%** ± 0.5 | 67.7% / 66.8% / 67.6% | 1.012 | 96,265 | 97,596 | 0.137 | 0.70 | 690 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **67.2%** ± 0.3 | 67.6% / 67.2% / 67.0% | 0.981 | 20,327 | 336,832 | 0.095 | 3.31 | 200 |
| gru-rows | recurrent net (GRU, 96 units) reading the image one row at a time, top to bottom | **67.1%** ± 0.1 | 67.1% / 67.0% / 67.2% | 1.024 | 36,967 | 1,000,608 | 0.092 | 1.82 | 67 |
| knn | 5 nearest neighbours by pixel distance (no learning: remembers every training image) | **67.0%** ± 0.0 | 67.0% / 67.0% / 67.0% | 1.801 | 6,283,760 | 6,283,760 | 0.000 | 0.01 | 11 |
| sparc-6 | SPARC-dev-6: SPARC-dev-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **66.9%** ± 0.1 | 67.0% / 66.9% / 66.8% | 0.977 | 96,262 | 99,109 | 0.275 | 0.70 | 675 |
| s8-static | SPARC-dev-8 neurons and wiring, frozen in place, no rewiring (what physics and rewiring add) | **66.9%** ± 0.1 | 66.8% / 67.0% / 66.8% | 1.016 | 96,233 | 97,684 | 0.117 | 0.69 | 685 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **66.8%** ± 0.2 | 66.6% / 66.9% / 67.0% | 1.015 | 96,261 | 97,836 | 0.129 | 0.69 | 683 |
| logistic | one dense layer 784 -> 10 (the floor) | **58.7%** ± 1.1 | 57.6% / 59.8% / 58.8% | 1.512 | 5,495 | 5,488 | 0.003 | 10.69 | 10,702 |
| svm-linear | linear support vector machine (one hinge-loss layer 784 -> classes) | **57.1%** ± 1.4 | 55.6% / 58.5% / 57.2% | 1.536 | 5,495 | 5,488 | 0.003 | 10.39 | 10,405 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| boosted | 70.3% | 70.3% | 70.3% |
| forest | 70.0% | 70.0% | 70.0% |
| mlp-w2 | 67.5% | 68.3% | 69.0% |
| mlp-128 | 67.9% | 68.6% | 69.0% |
| cnn-dw | 67.4% | 67.8% | 68.2% |
| snn-w2 | 66.3% | 65.7% | 67.5% |
| sparc-7 | 64.5% | 67.1% | 67.3% |
| cnn | 67.0% | 67.1% | 67.2% |
| gru-rows | 66.8% | 66.9% | 67.1% |
| knn | 67.0% | 67.0% | 67.0% |
| sparc-6 | 67.1% | 67.3% | 66.9% |
| s8-static | 66.1% | 67.0% | 66.9% |
| sparc-8 | 66.0% | 67.0% | 66.8% |
| logistic | 48.9% | 53.3% | 58.7% |
| svm-linear | 40.0% | 48.6% | 57.1% |
