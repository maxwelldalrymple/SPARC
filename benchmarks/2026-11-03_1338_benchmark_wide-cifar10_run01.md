# Benchmark: wide-cifar10 vs basic networks (2026-11-03 13:38)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| boosted | gradient-boosted trees: 100 rounds, each tree fixing the last ones' mistakes (scikit-learn; deterministic, so one fit serves every seed) | **46.6%** ± 0.0 | 46.6% / 46.6% / 46.6% | 1.564 | 61,000 | 11,109 | 3.386 | 0.76 | 4,195 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **46.0%** ± 0.9 | 46.4% / 46.7% / 45.0% | 1.532 | 20,522 | 337,024 | 0.111 | 2.24 | 136 |
| cnn-dw | tiny depthwise-separable convolutional net (MobileNet-style, 16-32-64 channels, batch norm) | **45.2%** ± 1.9 | 44.1% / 44.0% / 47.3% | 1.524 | 4,170 | 356,576 | 0.521 | 10.83 | 127 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **42.1%** ± 0.4 | 42.6% / 42.0% / 41.8% | 1.679 | 101,770 | 101,632 | 0.008 | 0.41 | 415 |
| forest | random forest: 100 decision trees, each from a random sample of images (scikit-learn) | **41.4%** ± 0.7 | 41.9% / 41.7% / 40.6% | 1.777 | 2,139,559 | 3,965 | 1.724 | 0.02 | 10,450 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **41.3%** ± 0.3 | 41.4% / 40.9% / 41.6% | 1.673 | 99,747 | 99,580 | 0.010 | 0.41 | 415 |
| gru-rows | recurrent net (GRU, 96 units) reading the image one row at a time, top to bottom | **38.8%** ± 0.9 | 38.0% / 39.8% / 38.6% | 1.701 | 37,258 | 1,000,896 | 0.110 | 1.04 | 39 |
| s8-static | SPARC-dev-8 neurons and wiring, frozen in place, no rewiring (what physics and rewiring add) | **37.1%** ± 0.7 | 37.9% / 36.4% / 37.0% | 1.808 | 96,264 | 97,343 | 0.154 | 0.39 | 381 |
| sparc-7 | SPARC-dev-7: SPARC-dev-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **36.9%** ± 0.8 | 37.8% / 36.7% / 36.3% | 1.786 | 96,300 | 97,125 | 0.176 | 0.38 | 380 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **36.2%** ± 0.8 | 36.9% / 35.2% / 36.4% | 1.819 | 96,310 | 97,496 | 0.166 | 0.38 | 371 |
| sparc-6 | SPARC-dev-6: SPARC-dev-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **35.2%** ± 0.5 | 35.6% / 35.2% / 34.6% | 1.823 | 96,297 | 99,326 | 0.345 | 0.37 | 354 |
| logistic | one dense layer 784 -> 10 (the floor) | **30.3%** ± 0.7 | 30.2% / 29.6% / 31.0% | 2.022 | 7,850 | 7,840 | 0.004 | 3.86 | 3,863 |
| knn | 5 nearest neighbours by pixel distance (no learning: remembers every training image) | **29.5%** ± 0.0 | 29.5% / 29.5% / 29.5% | 3.923 | 31,360,000 | 31,360,000 | 0.000 | 0.00 | 1 |
| svm-linear | linear support vector machine (one hinge-loss layer 784 -> classes) | **29.4%** ± 1.0 | 28.3% / 29.8% / 30.2% | 2.034 | 7,850 | 7,840 | 0.004 | 3.75 | 3,756 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-dev-3-w2) | **13.6%** ± 4.3 | 12.5% / 18.2% / 9.9% | 2.246 | 99,914 | 152,007 | 0.108 | 0.14 | 89 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| boosted | 46.6% | 46.6% | 46.6% |
| cnn | 41.0% | 44.4% | 46.0% |
| cnn-dw | 34.1% | 37.5% | 45.2% |
| mlp-128 | 37.4% | 40.0% | 42.1% |
| forest | 41.4% | 41.4% | 41.4% |
| mlp-w2 | 36.5% | 39.1% | 41.3% |
| gru-rows | 31.0% | 35.1% | 38.8% |
| s8-static | 30.8% | 34.5% | 37.1% |
| sparc-7 | 31.9% | 34.8% | 36.9% |
| sparc-8 | 30.7% | 34.0% | 36.2% |
| sparc-6 | 32.2% | 33.2% | 35.2% |
| logistic | 29.6% | 30.0% | 30.3% |
| knn | 29.5% | 29.5% | 29.5% |
| svm-linear | 29.0% | 29.3% | 29.4% |
| snn-w2 | 11.8% | 12.2% | 13.6% |
