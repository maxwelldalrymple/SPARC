# Benchmark: wide-kmnist vs basic networks (2026-11-03 13:38)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| knn | 5 nearest neighbours by pixel distance (no learning: remembers every training image) | **96.0%** ± 0.0 | 96.0% / 96.0% / 96.0% | 0.196 | 31,360,000 | 31,360,000 | 0.000 | 0.00 | 3 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **95.8%** ± 0.2 | 95.6% / 95.9% / 95.8% | 0.144 | 20,522 | 337,024 | 0.108 | 4.67 | 284 |
| boosted | gradient-boosted trees: 100 rounds, each tree fixing the last ones' mistakes (scikit-learn; deterministic, so one fit serves every seed) | **94.8%** ± 0.0 | 94.8% / 94.8% / 94.8% | 0.164 | 61,000 | 10,150 | 7.120 | 1.55 | 9,340 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **93.8%** ± 0.4 | 94.0% / 94.1% / 93.4% | 0.204 | 101,770 | 101,632 | 0.008 | 0.92 | 923 |
| forest | random forest: 100 decision trees, each from a random sample of images (scikit-learn) | **93.7%** ± 0.3 | 93.3% / 93.9% / 93.8% | 0.458 | 969,387 | 2,852 | 0.649 | 0.10 | 32,842 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **93.6%** ± 0.2 | 93.4% / 93.7% / 93.8% | 0.208 | 99,747 | 99,580 | 0.009 | 0.94 | 940 |
| gru-rows | recurrent net (GRU, 96 units) reading the image one row at a time, top to bottom | **93.4%** ± 0.1 | 93.5% / 93.3% / 93.3% | 0.226 | 37,258 | 1,000,896 | 0.100 | 2.51 | 93 |
| sparc-7 | SPARC-dev-7: SPARC-dev-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **91.8%** ± 0.1 | 92.0% / 91.8% / 91.8% | 0.284 | 96,296 | 97,445 | 0.176 | 0.95 | 943 |
| sparc-6 | SPARC-dev-6: SPARC-dev-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **91.8%** ± 0.5 | 92.3% / 91.7% / 91.3% | 0.276 | 96,294 | 99,658 | 0.361 | 0.95 | 921 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **91.6%** ± 0.4 | 92.0% / 91.1% / 91.6% | 0.292 | 96,304 | 97,834 | 0.160 | 0.95 | 936 |
| s8-static | SPARC-dev-8 neurons and wiring, frozen in place, no rewiring (what physics and rewiring add) | **91.1%** ± 0.7 | 91.8% / 90.5% / 91.0% | 0.297 | 96,264 | 97,618 | 0.162 | 0.95 | 933 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-dev-3-w2) | **89.0%** ± 0.6 | 88.8% / 89.6% / 88.5% | 0.395 | 99,914 | 144,440 | 0.104 | 0.89 | 616 |
| cnn-dw | tiny depthwise-separable convolutional net (MobileNet-style, 16-32-64 channels, batch norm) | **87.2%** ± 0.7 | 87.2% / 87.8% / 86.5% | 0.432 | 4,170 | 356,576 | 0.526 | 20.90 | 244 |
| logistic | one dense layer 784 -> 10 (the floor) | **81.6%** ± 0.0 | 81.6% / 81.5% / 81.6% | 0.599 | 7,850 | 7,840 | 0.004 | 10.39 | 10,406 |
| svm-linear | linear support vector machine (one hinge-loss layer 784 -> classes) | **80.7%** ± 0.4 | 80.9% / 80.9% / 80.2% | 0.778 | 7,850 | 7,840 | 0.004 | 10.28 | 10,291 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| knn | 96.0% | 96.0% | 96.0% |
| cnn | 90.8% | 94.2% | 95.8% |
| boosted | 94.8% | 94.8% | 94.8% |
| mlp-128 | 90.8% | 92.8% | 93.8% |
| forest | 93.7% | 93.7% | 93.7% |
| mlp-w2 | 90.8% | 93.1% | 93.6% |
| gru-rows | 86.0% | 91.0% | 93.4% |
| sparc-7 | 88.6% | 90.7% | 91.8% |
| sparc-6 | 89.2% | 91.3% | 91.8% |
| sparc-8 | 88.2% | 90.5% | 91.6% |
| s8-static | 88.5% | 90.5% | 91.1% |
| snn-w2 | 86.8% | 87.7% | 89.0% |
| cnn-dw | 74.6% | 83.6% | 87.2% |
| logistic | 80.5% | 81.5% | 81.6% |
| svm-linear | 80.2% | 80.5% | 80.7% |
