# Benchmark: wide-svhn vs basic networks (2026-11-03 13:38)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **81.9%** ± 1.1 | 83.0% / 81.9% / 80.8% | 0.629 | 20,522 | 337,024 | 0.108 | 3.99 | 243 |
| gru-rows | recurrent net (GRU, 96 units) reading the image one row at a time, top to bottom | **72.8%** ± 1.0 | 73.8% / 71.9% / 72.5% | 0.874 | 37,258 | 1,000,896 | 0.108 | 1.95 | 73 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **72.6%** ± 0.4 | 72.1% / 72.9% / 72.8% | 0.883 | 99,747 | 99,580 | 0.010 | 0.73 | 729 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **72.3%** ± 0.3 | 72.0% / 72.4% / 72.6% | 0.897 | 101,770 | 101,632 | 0.008 | 0.71 | 712 |
| boosted | gradient-boosted trees: 100 rounds, each tree fixing the last ones' mistakes (scikit-learn; deterministic, so one fit serves every seed) | **71.1%** ± 0.0 | 71.1% / 71.1% / 71.1% | 0.995 | 61,000 | 11,052 | 3.296 | 1.17 | 6,433 |
| forest | random forest: 100 decision trees, each from a random sample of images (scikit-learn) | **69.9%** ± 0.3 | 69.8% / 69.7% / 70.2% | 1.264 | 1,815,715 | 4,249 | 1.723 | 0.04 | 16,451 |
| sparc-6 | SPARC-dev-6: SPARC-dev-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **66.2%** ± 1.6 | 65.6% / 64.9% / 68.0% | 1.095 | 96,303 | 98,578 | 0.331 | 0.69 | 671 |
| sparc-7 | SPARC-dev-7: SPARC-dev-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **66.2%** ± 1.5 | 64.8% / 65.8% / 67.8% | 1.090 | 96,310 | 96,712 | 0.175 | 0.69 | 684 |
| s8-static | SPARC-dev-8 neurons and wiring, frozen in place, no rewiring (what physics and rewiring add) | **65.1%** ± 2.3 | 66.5% / 62.5% / 66.2% | 1.137 | 96,264 | 96,918 | 0.153 | 0.68 | 672 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **64.1%** ± 2.7 | 62.3% / 62.9% / 67.2% | 1.145 | 96,343 | 97,096 | 0.166 | 0.67 | 661 |
| knn | 5 nearest neighbours by pixel distance (no learning: remembers every training image) | **49.5%** ± 0.0 | 49.5% / 49.5% / 49.5% | 2.605 | 31,360,000 | 31,360,000 | 0.000 | 0.00 | 2 |
| cnn-dw | tiny depthwise-separable convolutional net (MobileNet-style, 16-32-64 channels, batch norm) | **47.3%** ± 2.1 | 45.2% / 47.2% / 49.5% | 1.545 | 4,170 | 356,576 | 0.521 | 11.35 | 133 |
| logistic | one dense layer 784 -> 10 (the floor) | **22.8%** ± 0.2 | 22.6% / 23.1% / 22.7% | 2.189 | 7,850 | 7,840 | 0.004 | 2.90 | 2,904 |
| svm-linear | linear support vector machine (one hinge-loss layer 784 -> classes) | **22.1%** ± 0.5 | 22.4% / 22.3% / 21.5% | 2.197 | 7,850 | 7,840 | 0.004 | 2.81 | 2,817 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-dev-3-w2) | **18.8%** ± 13.7 | 33.8% / 15.7% / 7.0% | 2.121 | 99,914 | 152,366 | 0.105 | 0.19 | 124 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 72.7% | 79.8% | 81.9% |
| gru-rows | 41.8% | 64.7% | 72.8% |
| mlp-w2 | 63.0% | 69.6% | 72.6% |
| mlp-128 | 64.5% | 70.1% | 72.3% |
| boosted | 71.1% | 71.1% | 71.1% |
| forest | 69.9% | 69.9% | 69.9% |
| sparc-6 | 52.5% | 62.3% | 66.2% |
| sparc-7 | 45.6% | 61.4% | 66.2% |
| s8-static | 38.4% | 59.8% | 65.1% |
| sparc-8 | 39.1% | 58.3% | 64.1% |
| knn | 49.5% | 49.5% | 49.5% |
| cnn-dw | 35.3% | 40.8% | 47.3% |
| logistic | 21.7% | 22.0% | 22.8% |
| svm-linear | 21.4% | 21.7% | 22.1% |
| snn-w2 | 12.5% | 15.8% | 18.8% |
