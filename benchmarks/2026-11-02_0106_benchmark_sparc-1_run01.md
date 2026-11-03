# Benchmark: SPARC-1 vs basic networks (2026-11-02 01:06)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (LeNet-style) | **97.8%** ± 0.4 | 97.4% / 98.1% / 98.0% | 0.070 | 20,522 | 337,024 | 0.162 | 4.77 | 290 |
| mlp-128 | dense relu net 784 -> 128 -> 10 | **95.7%** ± 0.2 | 95.7% / 95.9% / 95.5% | 0.155 | 101,770 | 101,632 | 0.012 | 0.94 | 941 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **92.0%** ± 0.9 | 92.2% / 92.8% / 91.0% | 0.281 | 24,410 | 24,242 | 0.014 | 3.77 | 3,794 |
| logistic | one dense layer 784 -> 10 | **91.4%** ± 0.2 | 91.2% / 91.3% / 91.7% | 0.336 | 7,850 | 7,840 | 0.006 | 11.65 | 11,660 |
| sparc-static | SPARC neurons frozen in place, no rewiring | **88.4%** ± 1.1 | 89.6% / 88.0% / 87.5% | 0.443 | 20,966 | 23,426 | 1.032 | 4.22 | 3,773 |
| SPARC-1 | SPARC, full model | **77.3%** ± 3.5 | 76.3% / 81.2% / 74.4% | 0.762 | 22,397 | 35,685 | 1.428 | 3.45 | 2,167 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 95.7% | 97.3% | 97.8% |
| mlp-128 | 93.0% | 94.8% | 95.7% |
| mlp-layout | 87.7% | 90.9% | 92.0% |
| logistic | 89.5% | 90.8% | 91.4% |
| sparc-static | 78.3% | 84.8% | 88.4% |
| SPARC-1 | 72.0% | 78.4% | 77.3% |
