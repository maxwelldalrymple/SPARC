# Benchmark: wide-emnist vs basic networks (2026-11-03 13:38)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **88.0%** ± 0.4 | 88.3% / 87.5% / 88.2% | 0.377 | 21,562 | 338,048 | 0.097 | 4.08 | 260 |
| boosted | gradient-boosted trees: 100 rounds, each tree fixing the last ones' mistakes (scikit-learn; deterministic, so one fit serves every seed) | **85.5%** ± 0.0 | 85.5% / 85.5% / 85.5% | 0.471 | 158,600 | 28,722 | 17.892 | 0.54 | 2,979 |
| forest | random forest: 100 decision trees, each from a random sample of images (scikit-learn) | **85.4%** ± 0.2 | 85.2% / 85.5% / 85.5% | 0.768 | 1,430,502 | 3,481 | 0.696 | 0.06 | 24,538 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **84.7%** ± 0.8 | 84.4% / 84.2% / 85.6% | 0.514 | 100,339 | 100,156 | 0.008 | 0.84 | 846 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **84.7%** ± 0.3 | 84.5% / 85.0% / 84.6% | 0.521 | 103,834 | 103,680 | 0.006 | 0.82 | 817 |
| gru-rows | recurrent net (GRU, 96 units) reading the image one row at a time, top to bottom | **84.2%** ± 0.6 | 84.7% / 84.4% / 83.5% | 0.504 | 38,810 | 1,002,432 | 0.097 | 2.17 | 84 |
| knn | 5 nearest neighbours by pixel distance (no learning: remembers every training image) | **83.3%** ± 0.0 | 83.3% / 83.3% / 83.3% | 0.719 | 31,360,000 | 31,360,000 | 0.000 | 0.00 | 3 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **77.7%** ± 1.2 | 78.8% / 76.4% / 77.9% | 0.815 | 96,477 | 98,034 | 0.159 | 0.81 | 793 |
| sparc-7 | SPARC-dev-7: SPARC-dev-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **77.5%** ± 0.6 | 77.8% / 76.8% / 77.8% | 0.817 | 96,452 | 97,645 | 0.167 | 0.80 | 794 |
| sparc-6 | SPARC-dev-6: SPARC-dev-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **77.2%** ± 3.0 | 79.3% / 73.8% / 78.6% | 0.790 | 96,446 | 100,077 | 0.296 | 0.80 | 772 |
| s8-static | SPARC-dev-8 neurons and wiring, frozen in place, no rewiring (what physics and rewiring add) | **77.0%** ± 1.9 | 78.1% / 74.8% / 78.0% | 0.823 | 96,420 | 97,778 | 0.120 | 0.80 | 787 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-dev-3-w2) | **76.1%** ± 1.4 | 77.4% / 76.2% / 74.7% | 0.794 | 100,522 | 142,770 | 0.084 | 0.76 | 533 |
| cnn-dw | tiny depthwise-separable convolutional net (MobileNet-style, 16-32-64 channels, batch norm) | **75.8%** ± 3.7 | 71.5% / 77.7% / 78.0% | 0.806 | 5,210 | 357,600 | 0.490 | 14.54 | 212 |
| logistic | one dense layer 784 -> 10 (the floor) | **70.6%** ± 0.4 | 71.0% / 70.2% / 70.5% | 1.058 | 20,410 | 20,384 | 0.004 | 3.46 | 3,462 |
| svm-linear | linear support vector machine (one hinge-loss layer 784 -> classes) | **67.8%** ± 0.2 | 67.9% / 67.6% / 67.9% | 1.391 | 20,410 | 20,384 | 0.005 | 3.32 | 3,326 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 82.6% | 86.2% | 88.0% |
| boosted | 85.5% | 85.5% | 85.5% |
| forest | 85.4% | 85.4% | 85.4% |
| mlp-w2 | 78.8% | 82.7% | 84.7% |
| mlp-128 | 79.1% | 82.9% | 84.7% |
| gru-rows | 67.1% | 80.5% | 84.2% |
| knn | 83.3% | 83.3% | 83.3% |
| sparc-8 | 66.8% | 75.0% | 77.7% |
| sparc-7 | 67.0% | 75.9% | 77.5% |
| sparc-6 | 71.3% | 75.4% | 77.2% |
| s8-static | 66.0% | 74.6% | 77.0% |
| snn-w2 | 71.5% | 74.5% | 76.1% |
| cnn-dw | 59.6% | 72.7% | 75.8% |
| logistic | 68.3% | 70.2% | 70.6% |
| svm-linear | 66.0% | 67.3% | 67.8% |
