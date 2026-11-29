# Benchmark: SPARC-5 organamnist vs basic networks (2026-11-02 19:31)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **93.7%** ± 0.5 | 93.3% / 93.5% / 94.2% | 0.203 | 99,784 | 99,616 | 0.015 | 0.94 | 940 |
| sparc-5 | SPARC-5: SPARC-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine | **93.4%** ± 0.5 | 93.6% / 92.8% / 93.8% | 0.227 | 96,327 | 101,213 | 0.599 | 0.97 | 922 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **93.2%** ± 0.1 | 93.2% / 93.1% / 93.3% | 0.236 | 101,899 | 101,760 | 0.012 | 0.91 | 916 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **92.5%** ± 0.6 | 93.1% / 92.0% / 92.2% | 0.263 | 99,952 | 140,517 | 0.108 | 0.92 | 658 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **92.4%** ± 0.7 | 92.2% / 91.8% / 93.2% | 0.260 | 96,326 | 100,994 | 0.562 | 0.96 | 915 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **89.8%** ± 0.5 | 90.3% / 89.5% / 89.6% | 0.326 | 20,587 | 337,088 | 0.170 | 4.36 | 266 |
| logistic | one dense layer 784 -> 10 (the floor) | **71.2%** ± 0.0 | 71.2% / 71.2% / 71.2% | 0.870 | 8,635 | 8,624 | 0.006 | 8.25 | 8,262 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | 80.1% | 86.9% | 89.9% | 91.3% | 92.6% | 93.2% | 93.6% | 93.8% | 93.7% |
| sparc-5 | 81.5% | 85.3% | 87.5% | 88.9% | 91.6% | 92.3% | 93.0% | 93.3% | 93.4% |
| mlp-128 | 81.0% | 87.2% | 89.7% | 91.3% | 92.2% | 92.7% | 93.2% | 93.2% | 93.2% |
| snn-w2 | 73.6% | 80.2% | 83.2% | 86.2% | 88.5% | 90.5% | 91.6% | 92.5% | 92.5% |
| sparc-4 | 79.7% | 83.8% | 85.5% | 88.3% | 90.1% | 91.1% | 91.9% | 92.0% | 92.4% |
| cnn | 72.0% | 80.2% | 83.7% | 86.1% | 87.4% | 88.0% | 89.6% | 89.6% | 89.8% |
| logistic | 67.4% | 69.5% | 70.1% | 70.7% | 71.3% | 71.3% | 71.2% | 71.3% | 71.2% |
