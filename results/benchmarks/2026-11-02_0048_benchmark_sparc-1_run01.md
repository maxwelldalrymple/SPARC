# Benchmark: SPARC-1 vs basic networks (2026-11-02 00:48)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Time per run |
|---|---|---|---|---|---|---|
| cnn | small convolutional net (LeNet-style) | **97.8%** ± 0.4 | 97.4% / 98.1% / 98.0% | 0.070 | 20,522 | 44 s |
| mlp-128 | dense relu net 784 -> 128 -> 10 | **95.7%** ± 0.2 | 95.7% / 95.9% / 95.5% | 0.155 | 101,770 | 5 s |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **92.0%** ± 0.9 | 92.2% / 92.8% / 91.0% | 0.281 | 24,410 | 4 s |
| logistic | one dense layer 784 -> 10 | **91.4%** ± 0.2 | 91.2% / 91.3% / 91.7% | 0.336 | 7,850 | 2 s |
| sparc-static | SPARC neurons frozen in place, no rewiring | **88.4%** ± 1.1 | 89.6% / 88.0% / 87.5% | 0.443 | 20,966 | 379 s |
| SPARC-1 | SPARC, full model | **77.3%** ± 3.5 | 76.3% / 81.2% / 74.4% | 0.762 | 22,397 | 423 s |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 95.7% | 97.3% | 97.8% |
| mlp-128 | 93.0% | 94.8% | 95.7% |
| mlp-layout | 87.7% | 90.9% | 92.0% |
| logistic | 89.5% | 90.8% | 91.4% |
| sparc-static | 78.3% | 84.8% | 88.4% |
| SPARC-1 | 72.0% | 78.4% | 77.3% |
