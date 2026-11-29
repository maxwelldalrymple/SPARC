# Benchmark: wide-fashion vs basic networks (2026-11-03 13:38)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| boosted | gradient-boosted trees: 100 rounds, each tree fixing the last ones' mistakes (scikit-learn; deterministic, so one fit serves every seed) | **89.8%** ± 0.0 | 89.8% / 89.8% / 89.8% | 0.261 | 61,000 | 11,608 | 5.477 | 1.47 | 7,740 |
| forest | random forest: 100 decision trees, each from a random sample of images (scikit-learn) | **87.6%** ± 0.1 | 87.5% / 87.5% / 87.7% | 0.371 | 691,502 | 3,514 | 0.987 | 0.13 | 24,924 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **87.4%** ± 0.1 | 87.4% / 87.5% / 87.2% | 0.342 | 99,747 | 99,580 | 0.010 | 0.88 | 877 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **87.2%** ± 0.4 | 87.6% / 87.2% / 86.9% | 0.340 | 101,770 | 101,632 | 0.008 | 0.86 | 858 |
| s8-static | SPARC-dev-8 neurons and wiring, frozen in place, no rewiring (what physics and rewiring add) | **87.1%** ± 0.3 | 87.2% / 86.7% / 87.3% | 0.372 | 96,264 | 97,833 | 0.159 | 0.90 | 890 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **86.6%** ± 0.6 | 86.0% / 87.1% / 86.8% | 0.378 | 96,306 | 98,054 | 0.168 | 0.90 | 883 |
| sparc-7 | SPARC-dev-7: SPARC-dev-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **86.4%** ± 0.1 | 86.4% / 86.3% / 86.6% | 0.377 | 96,300 | 97,704 | 0.181 | 0.90 | 884 |
| sparc-6 | SPARC-dev-6: SPARC-dev-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **86.1%** ± 0.4 | 86.5% / 86.0% / 85.8% | 0.384 | 96,299 | 100,115 | 0.343 | 0.89 | 860 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **85.1%** ± 0.8 | 84.4% / 85.0% / 85.9% | 0.401 | 20,522 | 337,024 | 0.109 | 4.15 | 252 |
| gru-rows | recurrent net (GRU, 96 units) reading the image one row at a time, top to bottom | **84.7%** ± 1.4 | 85.2% / 85.8% / 83.2% | 0.422 | 37,258 | 1,000,896 | 0.108 | 2.27 | 85 |
| logistic | one dense layer 784 -> 10 (the floor) | **84.6%** ± 0.3 | 84.5% / 85.0% / 84.3% | 0.429 | 7,850 | 7,840 | 0.004 | 10.77 | 10,789 |
| svm-linear | linear support vector machine (one hinge-loss layer 784 -> classes) | **84.4%** ± 0.2 | 84.2% / 84.6% / 84.5% | 0.588 | 7,850 | 7,840 | 0.004 | 10.75 | 10,767 |
| knn | 5 nearest neighbours by pixel distance (no learning: remembers every training image) | **84.4%** ± 0.0 | 84.4% / 84.4% / 84.4% | 0.610 | 31,360,000 | 31,360,000 | 0.000 | 0.00 | 3 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-dev-3-w2) | **83.3%** ± 0.6 | 82.7% / 83.7% / 83.7% | 0.474 | 99,914 | 149,669 | 0.106 | 0.83 | 557 |
| cnn-dw | tiny depthwise-separable convolutional net (MobileNet-style, 16-32-64 channels, batch norm) | **82.4%** ± 0.7 | 81.7% / 82.4% / 83.0% | 0.489 | 4,170 | 356,576 | 0.515 | 19.75 | 231 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| boosted | 89.8% | 89.8% | 89.8% |
| forest | 87.6% | 87.6% | 87.6% |
| mlp-w2 | 85.0% | 86.3% | 87.4% |
| mlp-128 | 85.5% | 86.1% | 87.2% |
| s8-static | 83.5% | 85.9% | 87.1% |
| sparc-8 | 83.5% | 86.3% | 86.6% |
| sparc-7 | 84.1% | 85.9% | 86.4% |
| sparc-6 | 84.5% | 85.8% | 86.1% |
| cnn | 80.0% | 83.7% | 85.1% |
| gru-rows | 79.0% | 83.0% | 84.7% |
| logistic | 82.4% | 83.8% | 84.6% |
| svm-linear | 83.0% | 83.8% | 84.4% |
| knn | 84.4% | 84.4% | 84.4% |
| snn-w2 | 80.6% | 81.1% | 83.3% |
| cnn-dw | 75.4% | 79.5% | 82.4% |
