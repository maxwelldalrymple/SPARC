# Benchmark: SPARC-5 mnist vs basic networks (2026-11-02 17:55)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **98.6%** ± 0.1 | 98.7% / 98.6% / 98.6% | 0.043 | 20,522 | 337,024 | 0.120 | 4.81 | 293 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **97.1%** ± 0.2 | 97.0% / 97.2% / 97.2% | 0.095 | 101,770 | 101,632 | 0.009 | 0.95 | 956 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **96.9%** ± 0.3 | 97.0% / 97.0% / 96.5% | 0.097 | 99,747 | 99,580 | 0.011 | 0.97 | 973 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **96.4%** ± 0.1 | 96.5% / 96.3% / 96.4% | 0.145 | 99,914 | 136,062 | 0.127 | 0.96 | 708 |
| sparc-5 | SPARC-5: SPARC-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine | **96.2%** ± 0.2 | 96.4% / 96.2% / 96.0% | 0.143 | 96,300 | 100,266 | 0.544 | 1.00 | 959 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **96.1%** ± 0.1 | 96.0% / 96.2% / 96.1% | 0.144 | 96,299 | 99,956 | 0.615 | 1.00 | 962 |
| logistic | one dense layer 784 -> 10 (the floor) | **91.3%** ± 0.1 | 91.4% / 91.2% / 91.3% | 0.327 | 7,850 | 7,840 | 0.004 | 11.63 | 11,650 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| cnn | 96.3% | 97.6% | 98.2% | 98.2% | 98.2% | 98.5% | 98.6% | 98.6% | 98.6% |
| mlp-128 | 94.7% | 95.9% | 96.3% | 96.7% | 97.0% | 97.1% | 97.2% | 97.1% | 97.1% |
| mlp-w2 | 94.6% | 95.7% | 96.5% | 96.5% | 96.8% | 96.9% | 96.9% | 96.8% | 96.9% |
| snn-w2 | 93.0% | 94.2% | 95.2% | 95.3% | 95.9% | 96.1% | 96.5% | 96.4% | 96.4% |
| sparc-5 | 93.8% | 94.6% | 95.2% | 95.5% | 95.9% | 96.2% | 96.2% | 96.2% | 96.2% |
| sparc-4 | 93.3% | 94.4% | 95.0% | 95.5% | 95.8% | 95.9% | 96.1% | 96.2% | 96.1% |
| logistic | 89.5% | 90.7% | 91.1% | 91.0% | 91.3% | 91.3% | 91.4% | 91.3% | 91.3% |
