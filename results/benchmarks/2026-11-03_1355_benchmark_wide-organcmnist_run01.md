# Benchmark: wide-organcmnist vs basic networks (2026-11-03 13:55)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| boosted | gradient-boosted trees: 100 rounds, each tree fixing the last ones' mistakes (scikit-learn; deterministic, so one fit serves every seed) | **92.1%** ± 0.0 | 92.1% / 92.1% / 92.1% | 0.264 | 67,100 | 11,834 | 5.119 | 1.37 | 7,783 |
| forest | random forest: 100 decision trees, each from a random sample of images (scikit-learn) | **89.3%** ± 0.2 | 89.1% / 89.5% / 89.3% | 0.542 | 442,589 | 3,117 | 1.326 | 0.20 | 28,649 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **81.8%** ± 0.7 | 82.5% / 81.6% / 81.2% | 0.557 | 99,784 | 99,616 | 0.007 | 0.82 | 821 |
| cnn-dw | tiny depthwise-separable convolutional net (MobileNet-style, 16-32-64 channels, batch norm) | **81.6%** ± 1.4 | 80.7% / 80.9% / 83.2% | 0.555 | 4,235 | 356,640 | 0.416 | 19.26 | 229 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **81.5%** ± 0.2 | 81.3% / 81.3% / 81.8% | 0.563 | 101,899 | 101,760 | 0.007 | 0.80 | 801 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **81.0%** ± 0.4 | 80.5% / 81.3% / 81.0% | 0.567 | 20,587 | 337,088 | 0.092 | 3.93 | 240 |
| sparc-6 | SPARC-dev-6: SPARC-dev-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **80.6%** ± 0.9 | 80.8% / 79.7% / 81.4% | 0.612 | 96,308 | 99,027 | 0.246 | 0.84 | 814 |
| gru-rows | recurrent net (GRU, 96 units) reading the image one row at a time, top to bottom | **79.6%** ± 1.1 | 80.0% / 78.4% / 80.4% | 0.611 | 37,355 | 1,000,992 | 0.080 | 2.13 | 80 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **79.4%** ± 0.8 | 79.3% / 78.6% / 80.2% | 0.653 | 96,325 | 97,529 | 0.124 | 0.82 | 814 |
| s8-static | SPARC-dev-8 neurons and wiring, frozen in place, no rewiring (what physics and rewiring add) | **79.0%** ± 0.7 | 79.0% / 78.3% / 79.6% | 0.676 | 96,275 | 97,374 | 0.113 | 0.82 | 811 |
| sparc-7 | SPARC-dev-7: SPARC-dev-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **78.6%** ± 0.8 | 79.5% / 78.2% / 78.1% | 0.663 | 96,311 | 97,156 | 0.127 | 0.82 | 809 |
| knn | 5 nearest neighbours by pixel distance (no learning: remembers every training image) | **77.5%** ± 0.0 | 77.5% / 77.5% / 77.5% | 0.700 | 16,921,072 | 16,921,072 | 0.000 | 0.00 | 5 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-dev-3-w2) | **76.4%** ± 2.2 | 78.8% / 74.5% / 75.8% | 0.765 | 99,952 | 139,246 | 0.098 | 0.76 | 548 |
| logistic | one dense layer 784 -> 10 (the floor) | **69.5%** ± 0.5 | 70.0% / 69.6% / 69.0% | 1.013 | 8,635 | 8,624 | 0.003 | 8.05 | 8,065 |
| svm-linear | linear support vector machine (one hinge-loss layer 784 -> classes) | **68.2%** ± 0.6 | 68.8% / 68.0% / 67.7% | 1.200 | 8,635 | 8,624 | 0.003 | 7.90 | 7,906 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| boosted | 92.1% | 92.1% | 92.1% |
| forest | 89.3% | 89.3% | 89.3% |
| mlp-w2 | 75.5% | 79.4% | 81.8% |
| cnn-dw | 74.6% | 80.0% | 81.6% |
| mlp-128 | 75.9% | 79.4% | 81.5% |
| cnn | 69.7% | 75.8% | 81.0% |
| sparc-6 | 75.6% | 78.2% | 80.6% |
| gru-rows | 68.5% | 76.5% | 79.6% |
| sparc-8 | 68.9% | 76.3% | 79.4% |
| s8-static | 68.4% | 76.2% | 79.0% |
| sparc-7 | 70.5% | 76.1% | 78.6% |
| knn | 77.5% | 77.5% | 77.5% |
| snn-w2 | 70.7% | 74.1% | 76.4% |
| logistic | 67.0% | 68.7% | 69.5% |
| svm-linear | 66.0% | 66.6% | 68.2% |
