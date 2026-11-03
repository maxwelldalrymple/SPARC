# Benchmark: wide-pneumoniamnist vs basic networks (2026-11-03 13:56)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **92.7%** ± 0.2 | 93.0% / 92.6% / 92.6% | 0.244 | 99,451 | 99,292 | 0.008 | 0.93 | 934 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **92.6%** ± 0.3 | 92.9% / 92.4% / 92.5% | 0.225 | 100,738 | 100,608 | 0.006 | 0.92 | 920 |
| boosted | gradient-boosted trees: 100 rounds, each tree fixing the last ones' mistakes (scikit-learn; deterministic, so one fit serves every seed) | **92.3%** ± 0.0 | 92.3% / 92.3% / 92.3% | 0.294 | 6,100 | 871 | 1.056 | 15.14 | 106,028 |
| sparc-6 | SPARC-dev-6: SPARC-dev-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **92.2%** ± 0.9 | 93.2% / 91.8% / 91.5% | 0.222 | 96,187 | 97,390 | 0.277 | 0.96 | 947 |
| sparc-7 | SPARC-dev-7: SPARC-dev-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **92.2%** ± 0.2 | 92.0% / 92.3% / 92.2% | 0.223 | 96,186 | 96,625 | 0.156 | 0.96 | 954 |
| forest | random forest: 100 decision trees, each from a random sample of images (scikit-learn) | **92.1%** ± 0.3 | 91.8% / 92.2% / 92.2% | 0.231 | 29,199 | 1,663 | 0.860 | 3.15 | 55,382 |
| s8-static | SPARC-dev-8 neurons and wiring, frozen in place, no rewiring (what physics and rewiring add) | **91.7%** ± 0.4 | 91.2% / 91.8% / 92.0% | 0.233 | 96,185 | 96,929 | 0.120 | 0.95 | 946 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-dev-3-w2) | **91.6%** ± 0.3 | 91.9% / 91.8% / 91.3% | 0.300 | 99,610 | 128,579 | 0.090 | 0.92 | 713 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **91.6%** ± 0.5 | 91.0% / 91.9% / 91.9% | 0.234 | 96,186 | 96,924 | 0.142 | 0.95 | 945 |
| knn | 5 nearest neighbours by pixel distance (no learning: remembers every training image) | **91.4%** ± 0.0 | 91.4% / 91.4% / 91.4% | 0.415 | 3,023,104 | 3,023,104 | 0.000 | 0.03 | 30 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **91.3%** ± 0.3 | 91.3% / 91.6% / 91.0% | 0.245 | 20,002 | 336,512 | 0.096 | 4.56 | 271 |
| gru-rows | recurrent net (GRU, 96 units) reading the image one row at a time, top to bottom | **90.4%** ± 0.8 | 90.8% / 91.0% / 89.5% | 0.252 | 36,482 | 1,000,128 | 0.097 | 2.48 | 90 |
| svm-linear | linear support vector machine (one hinge-loss layer 784 -> classes) | **89.7%** ± 0.5 | 89.2% / 90.0% / 90.0% | 0.347 | 1,570 | 1,568 | 0.003 | 57.15 | 57,228 |
| logistic | one dense layer 784 -> 10 (the floor) | **88.5%** ± 0.2 | 88.2% / 88.6% / 88.5% | 0.311 | 1,570 | 1,568 | 0.003 | 56.36 | 56,431 |
| cnn-dw | tiny depthwise-separable convolutional net (MobileNet-style, 16-32-64 channels, batch norm) | **87.8%** ± 0.9 | 86.8% / 88.0% / 88.6% | 0.290 | 3,650 | 356,064 | 0.457 | 24.06 | 247 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 91.8% | 92.3% | 92.7% |
| mlp-128 | 91.6% | 92.1% | 92.6% |
| boosted | 92.3% | 92.3% | 92.3% |
| sparc-6 | 91.0% | 91.8% | 92.2% |
| sparc-7 | 89.5% | 91.3% | 92.2% |
| forest | 92.1% | 92.1% | 92.1% |
| s8-static | 89.2% | 91.0% | 91.7% |
| snn-w2 | 86.8% | 90.8% | 91.6% |
| sparc-8 | 89.0% | 90.9% | 91.6% |
| knn | 91.4% | 91.4% | 91.4% |
| cnn | 86.0% | 91.3% | 91.3% |
| gru-rows | 88.3% | 90.5% | 90.4% |
| svm-linear | 86.1% | 88.5% | 89.7% |
| logistic | 85.4% | 87.7% | 88.5% |
| cnn-dw | 72.0% | 88.0% | 87.8% |
