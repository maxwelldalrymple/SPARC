# Benchmark: SPARC-5 fashion vs basic networks (2026-11-02 18:22)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **88.6%** ± 0.2 | 88.4% / 88.8% / 88.7% | 0.306 | 99,747 | 99,580 | 0.019 | 0.89 | 890 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **88.4%** ± 0.1 | 88.3% / 88.3% / 88.6% | 0.303 | 101,770 | 101,632 | 0.015 | 0.87 | 870 |
| sparc-5 | SPARC-5: SPARC-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine | **88.3%** ± 0.3 | 88.5% / 88.3% / 87.9% | 0.334 | 96,316 | 101,812 | 0.714 | 0.92 | 867 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **88.1%** ± 0.2 | 88.0% / 88.2% / 87.9% | 0.337 | 96,315 | 101,727 | 0.755 | 0.91 | 866 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **87.5%** ± 0.3 | 87.2% / 87.6% / 87.6% | 0.338 | 99,914 | 148,050 | 0.132 | 0.88 | 591 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **87.4%** ± 0.1 | 87.4% / 87.4% / 87.5% | 0.336 | 20,522 | 337,024 | 0.187 | 4.26 | 259 |
| logistic | one dense layer 784 -> 10 (the floor) | **85.0%** ± 0.2 | 85.2% / 84.9% / 85.0% | 0.415 | 7,850 | 7,840 | 0.007 | 10.83 | 10,844 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | 85.2% | 86.1% | 87.5% | 87.6% | 88.2% | 88.5% | 88.5% | 88.5% | 88.6% |
| mlp-128 | 85.4% | 86.3% | 87.2% | 87.9% | 88.1% | 88.4% | 88.3% | 88.5% | 88.4% |
| sparc-5 | 84.0% | 85.1% | 85.9% | 86.8% | 87.0% | 87.7% | 87.9% | 88.3% | 88.3% |
| sparc-4 | 83.2% | 84.7% | 85.0% | 86.3% | 86.7% | 87.2% | 87.5% | 87.8% | 88.1% |
| snn-w2 | 81.9% | 83.1% | 83.7% | 84.9% | 85.8% | 86.6% | 87.4% | 87.1% | 87.5% |
| cnn | 80.1% | 83.5% | 84.7% | 85.5% | 86.6% | 86.7% | 87.2% | 87.3% | 87.4% |
| logistic | 82.4% | 83.7% | 84.5% | 84.6% | 85.0% | 85.1% | 85.1% | 85.1% | 85.0% |
