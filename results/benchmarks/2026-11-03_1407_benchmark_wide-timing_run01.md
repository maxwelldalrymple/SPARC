# Benchmark: wide-timing vs basic networks (2026-11-03 14:07)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **98.4%** ± 0.0 | 98.4% | 0.065 | 20,522 | 337,024 | 0.147 | 4.79 | 292 |
| boosted | gradient-boosted trees: 100 rounds, each tree fixing the last ones' mistakes (scikit-learn; deterministic, so one fit serves every seed) | **97.2%** ± 0.0 | 97.2% | 0.087 | 61,000 | 10,323 | 1.761 | 1.59 | 9,421 |
| knn | 5 nearest neighbours by pixel distance (no learning: remembers every training image) | **96.7%** ± 0.0 | 96.7% | 0.160 | 31,360,000 | 31,360,000 | 0.000 | 0.00 | 3 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **96.5%** ± 0.0 | 96.5% | 0.111 | 99,747 | 99,580 | 0.012 | 0.97 | 970 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **96.5%** ± 0.0 | 96.5% | 0.119 | 101,770 | 101,632 | 0.011 | 0.95 | 949 |
| forest | random forest: 100 decision trees, each from a random sample of images (scikit-learn) | **96.2%** ± 0.0 | 96.2% | 0.280 | 722,190 | 3,184 | 0.091 | 0.13 | 30,198 |
| sparc-7 | SPARC-dev-7: SPARC-dev-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **95.9%** ± 0.0 | 95.9% | 0.147 | 96,303 | 97,033 | 0.053 | 1.00 | 988 |
| sparc-6 | SPARC-dev-6: SPARC-dev-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **95.8%** ± 0.0 | 95.8% | 0.162 | 96,302 | 98,829 | 0.103 | 0.99 | 969 |
| s8-static | SPARC-dev-8 neurons and wiring, frozen in place, no rewiring (what physics and rewiring add) | **95.3%** ± 0.0 | 95.3% | 0.162 | 96,276 | 97,209 | 0.032 | 0.99 | 981 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **95.2%** ± 0.0 | 95.2% | 0.167 | 96,312 | 97,369 | 0.040 | 0.99 | 978 |
| gru-rows | recurrent net (GRU, 96 units) reading the image one row at a time, top to bottom | **95.0%** ± 0.0 | 95.0% | 0.163 | 37,258 | 1,000,896 | 0.085 | 2.55 | 95 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-dev-3-w2) | **94.7%** ± 0.0 | 94.7% | 0.198 | 99,914 | 136,447 | 0.081 | 0.95 | 694 |
| cnn-dw | tiny depthwise-separable convolutional net (MobileNet-style, 16-32-64 channels, batch norm) | **94.2%** ± 0.0 | 94.2% | 0.215 | 4,170 | 356,576 | 2.250 | 22.59 | 264 |
| logistic | one dense layer 784 -> 10 (the floor) | **91.2%** ± 0.0 | 91.2% | 0.338 | 7,850 | 7,840 | 0.004 | 11.62 | 11,639 |
| svm-linear | linear support vector machine (one hinge-loss layer 784 -> classes) | **91.0%** ± 0.0 | 91.0% | 0.565 | 7,850 | 7,840 | 0.003 | 11.60 | 11,614 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 96.5% | 97.8% | 98.4% |
| boosted | 97.2% | 97.2% | 97.2% |
| knn | 96.7% | 96.7% | 96.7% |
| mlp-w2 | 94.7% | 95.9% | 96.5% |
| mlp-128 | 95.0% | 96.2% | 96.5% |
| forest | 96.2% | 96.2% | 96.2% |
| sparc-7 | 93.5% | 94.9% | 95.9% |
| sparc-6 | 94.3% | 94.8% | 95.8% |
| s8-static | 93.5% | 94.6% | 95.3% |
| sparc-8 | 93.4% | 94.3% | 95.2% |
| gru-rows | 90.0% | 94.3% | 95.0% |
| snn-w2 | 91.9% | 94.3% | 94.7% |
| cnn-dw | 91.0% | 93.2% | 94.2% |
| logistic | 89.3% | 90.7% | 91.2% |
| svm-linear | 90.0% | 90.8% | 91.0% |
