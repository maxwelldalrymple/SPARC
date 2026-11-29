# Benchmark: SPARC-5 kmnist vs basic networks (2026-11-02 18:57)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **97.1%** ± 0.3 | 97.4% / 96.9% / 96.9% | 0.103 | 20,522 | 337,024 | 0.183 | 4.73 | 288 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **95.0%** ± 0.2 | 95.2% / 94.8% / 95.0% | 0.177 | 99,747 | 99,580 | 0.017 | 0.95 | 955 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **95.0%** ± 0.6 | 95.5% / 95.2% / 94.3% | 0.177 | 101,770 | 101,632 | 0.015 | 0.93 | 935 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **93.3%** ± 0.3 | 93.6% / 93.2% / 93.0% | 0.242 | 99,914 | 143,953 | 0.122 | 0.93 | 648 |
| sparc-5 | SPARC-5: SPARC-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine | **93.1%** ± 0.5 | 93.5% / 93.2% / 92.5% | 0.259 | 96,302 | 101,291 | 0.726 | 0.97 | 919 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **92.6%** ± 0.7 | 93.5% / 92.5% / 92.0% | 0.268 | 96,301 | 101,097 | 0.730 | 0.96 | 916 |
| logistic | one dense layer 784 -> 10 (the floor) | **82.0%** ± 0.2 | 81.9% / 81.8% / 82.2% | 0.588 | 7,850 | 7,840 | 0.008 | 10.44 | 10,455 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| cnn | 90.8% | 94.2% | 95.6% | 96.1% | 96.4% | 97.0% | 97.0% | 97.0% | 97.1% |
| mlp-w2 | 90.8% | 92.9% | 93.9% | 94.5% | 94.7% | 94.9% | 95.0% | 95.1% | 95.0% |
| mlp-128 | 90.8% | 92.9% | 93.9% | 94.6% | 94.7% | 95.0% | 95.0% | 95.0% | 95.0% |
| snn-w2 | 86.3% | 88.9% | 90.2% | 91.0% | 92.2% | 93.0% | 93.3% | 93.4% | 93.3% |
| sparc-5 | 88.7% | 90.3% | 91.3% | 91.6% | 92.3% | 93.1% | 92.8% | 93.2% | 93.1% |
| sparc-4 | 88.2% | 89.8% | 90.2% | 91.5% | 91.7% | 92.5% | 92.7% | 92.7% | 92.6% |
| logistic | 80.5% | 81.4% | 81.5% | 81.8% | 81.9% | 81.9% | 82.0% | 82.0% | 82.0% |
