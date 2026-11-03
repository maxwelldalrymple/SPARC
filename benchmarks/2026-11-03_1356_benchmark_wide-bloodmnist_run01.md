# Benchmark: wide-bloodmnist vs basic networks (2026-11-03 13:56)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| boosted | gradient-boosted trees: 100 rounds, each tree fixing the last ones' mistakes (scikit-learn; deterministic, so one fit serves every seed) | **87.6%** ± 0.0 | 87.6% / 87.6% / 87.6% | 0.377 | 48,800 | 9,212 | 3.854 | 1.80 | 9,515 |
| forest | random forest: 100 decision trees, each from a random sample of images (scikit-learn) | **82.8%** ± 0.2 | 82.7% / 82.5% / 83.0% | 0.660 | 377,996 | 3,362 | 1.248 | 0.22 | 24,613 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **76.4%** ± 2.4 | 78.2% / 77.3% / 73.7% | 0.641 | 20,392 | 336,896 | 0.097 | 3.75 | 227 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **76.2%** ± 0.4 | 76.4% / 75.7% / 76.4% | 0.663 | 101,512 | 101,376 | 0.007 | 0.75 | 751 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **76.1%** ± 0.9 | 77.2% / 75.8% / 75.5% | 0.649 | 99,673 | 99,508 | 0.007 | 0.76 | 765 |
| sparc-6 | SPARC-dev-6: SPARC-dev-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **76.1%** ± 0.7 | 76.4% / 76.6% / 75.3% | 0.683 | 96,271 | 98,338 | 0.244 | 0.79 | 774 |
| cnn-dw | tiny depthwise-separable convolutional net (MobileNet-style, 16-32-64 channels, batch norm) | **75.4%** ± 1.5 | 76.3% / 76.2% / 73.6% | 0.680 | 4,040 | 356,448 | 0.441 | 18.66 | 211 |
| sparc-7 | SPARC-dev-7: SPARC-dev-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **74.9%** ± 1.1 | 76.0% / 75.0% / 73.8% | 0.712 | 96,273 | 96,892 | 0.130 | 0.78 | 773 |
| s8-static | SPARC-dev-8 neurons and wiring, frozen in place, no rewiring (what physics and rewiring add) | **74.0%** ± 0.9 | 74.8% / 74.3% / 73.0% | 0.723 | 96,243 | 97,067 | 0.107 | 0.77 | 763 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **73.7%** ± 1.6 | 74.5% / 74.8% / 71.9% | 0.721 | 96,285 | 97,156 | 0.126 | 0.77 | 759 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-dev-3-w2) | **73.2%** ± 0.7 | 73.5% / 73.7% / 72.4% | 0.747 | 99,838 | 129,999 | 0.084 | 0.73 | 563 |
| knn | 5 nearest neighbours by pixel distance (no learning: remembers every training image) | **71.9%** ± 0.0 | 71.9% / 71.9% / 71.9% | 1.137 | 11,832,128 | 11,832,128 | 0.000 | 0.01 | 6 |
| gru-rows | recurrent net (GRU, 96 units) reading the image one row at a time, top to bottom | **70.9%** ± 1.1 | 70.0% / 72.2% / 70.4% | 0.771 | 37,064 | 1,000,704 | 0.084 | 1.91 | 71 |
| svm-linear | linear support vector machine (one hinge-loss layer 784 -> classes) | **66.1%** ± 0.5 | 66.7% / 65.8% / 65.8% | 1.101 | 6,280 | 6,272 | 0.005 | 10.53 | 10,539 |
| logistic | one dense layer 784 -> 10 (the floor) | **65.9%** ± 0.1 | 65.8% / 65.8% / 66.0% | 0.973 | 6,280 | 6,272 | 0.004 | 10.49 | 10,502 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| boosted | 87.6% | 87.6% | 87.6% |
| forest | 82.8% | 82.8% | 82.8% |
| cnn | 70.3% | 74.2% | 76.4% |
| mlp-128 | 71.8% | 74.9% | 76.2% |
| mlp-w2 | 71.7% | 75.0% | 76.1% |
| sparc-6 | 70.4% | 74.8% | 76.1% |
| cnn-dw | 57.8% | 72.5% | 75.4% |
| sparc-7 | 66.7% | 71.2% | 74.9% |
| s8-static | 62.2% | 71.0% | 74.0% |
| sparc-8 | 62.5% | 71.2% | 73.7% |
| snn-w2 | 67.8% | 72.5% | 73.2% |
| knn | 71.9% | 71.9% | 71.9% |
| gru-rows | 60.3% | 69.0% | 70.9% |
| svm-linear | 62.1% | 64.5% | 66.1% |
| logistic | 61.4% | 64.5% | 65.9% |
