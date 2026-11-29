# Benchmark: wide-mnist vs basic networks (2026-11-03 13:38)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **98.2%** ± 0.2 | 98.4% / 98.0% / 98.2% | 0.063 | 20,522 | 337,024 | 0.109 | 4.79 | 291 |
| boosted | gradient-boosted trees: 100 rounds, each tree fixing the last ones' mistakes (scikit-learn; deterministic, so one fit serves every seed) | **97.2%** ± 0.0 | 97.2% / 97.2% / 97.2% | 0.087 | 61,000 | 10,323 | 7.492 | 1.59 | 9,421 |
| knn | 5 nearest neighbours by pixel distance (no learning: remembers every training image) | **96.7%** ± 0.0 | 96.7% / 96.7% / 96.7% | 0.160 | 31,360,000 | 31,360,000 | 0.000 | 0.00 | 3 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **96.5%** ± 0.3 | 96.5% / 96.8% / 96.2% | 0.117 | 101,770 | 101,632 | 0.008 | 0.95 | 949 |
| forest | random forest: 100 decision trees, each from a random sample of images (scikit-learn) | **96.4%** ± 0.3 | 96.2% / 96.4% / 96.7% | 0.279 | 722,117 | 3,147 | 0.397 | 0.13 | 30,627 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **96.4%** ± 0.3 | 96.5% / 96.6% / 96.0% | 0.118 | 99,747 | 99,580 | 0.010 | 0.97 | 968 |
| sparc-7 | SPARC-dev-7: SPARC-dev-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **95.6%** ± 0.3 | 95.9% / 95.8% / 95.2% | 0.151 | 96,292 | 97,150 | 0.174 | 0.99 | 984 |
| gru-rows | recurrent net (GRU, 96 units) reading the image one row at a time, top to bottom | **95.5%** ± 0.5 | 95.0% / 96.0% / 95.7% | 0.147 | 37,258 | 1,000,896 | 0.107 | 2.56 | 95 |
| sparc-6 | SPARC-dev-6: SPARC-dev-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **95.4%** ± 0.5 | 95.8% / 95.6% / 94.9% | 0.163 | 96,290 | 98,955 | 0.329 | 0.99 | 964 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **95.3%** ± 0.5 | 95.2% / 95.9% / 95.0% | 0.163 | 96,299 | 97,460 | 0.156 | 0.99 | 978 |
| s8-static | SPARC-dev-8 neurons and wiring, frozen in place, no rewiring (what physics and rewiring add) | **95.2%** ± 0.1 | 95.3% / 95.2% / 95.2% | 0.168 | 96,264 | 97,279 | 0.156 | 0.99 | 979 |
| cnn-dw | tiny depthwise-separable convolutional net (MobileNet-style, 16-32-64 channels, batch norm) | **94.9%** ± 0.6 | 94.2% / 95.3% / 95.1% | 0.186 | 4,170 | 356,576 | 0.525 | 22.75 | 266 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-dev-3-w2) | **94.3%** ± 0.4 | 94.7% / 94.2% / 94.0% | 0.212 | 99,914 | 136,430 | 0.108 | 0.94 | 691 |
| logistic | one dense layer 784 -> 10 (the floor) | **91.3%** ± 0.1 | 91.2% / 91.3% / 91.2% | 0.340 | 7,850 | 7,840 | 0.004 | 11.63 | 11,641 |
| svm-linear | linear support vector machine (one hinge-loss layer 784 -> classes) | **90.8%** ± 0.2 | 91.0% / 90.7% / 90.6% | 0.563 | 7,850 | 7,840 | 0.004 | 11.57 | 11,582 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 96.4% | 97.7% | 98.2% |
| boosted | 97.2% | 97.2% | 97.2% |
| knn | 96.7% | 96.7% | 96.7% |
| mlp-128 | 94.8% | 96.0% | 96.5% |
| forest | 96.4% | 96.4% | 96.4% |
| mlp-w2 | 94.6% | 95.8% | 96.4% |
| sparc-7 | 93.3% | 94.8% | 95.6% |
| gru-rows | 89.7% | 94.1% | 95.5% |
| sparc-6 | 94.1% | 94.9% | 95.4% |
| sparc-8 | 93.2% | 94.5% | 95.3% |
| s8-static | 93.1% | 94.6% | 95.2% |
| cnn-dw | 90.2% | 93.5% | 94.9% |
| snn-w2 | 92.7% | 93.7% | 94.3% |
| logistic | 89.5% | 90.8% | 91.3% |
| svm-linear | 90.1% | 90.7% | 90.8% |
