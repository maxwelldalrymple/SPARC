# Benchmark: SPARC-5 cifar10 vs basic networks (2026-11-02 19:59)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **49.8%** ± 1.0 | 49.2% / 50.9% / 49.1% | 1.438 | 20,522 | 337,024 | 0.166 | 2.42 | 148 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **44.3%** ± 0.3 | 44.2% / 44.7% / 44.0% | 1.579 | 99,747 | 99,580 | 0.015 | 0.44 | 445 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **44.0%** ± 0.4 | 44.5% / 43.7% / 43.9% | 1.599 | 101,770 | 101,632 | 0.013 | 0.43 | 433 |
| sparc-5 | SPARC-5: SPARC-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine | **37.8%** ± 0.5 | 38.0% / 37.3% / 38.1% | 1.769 | 96,315 | 101,037 | 0.656 | 0.39 | 374 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **37.3%** ± 0.2 | 37.4% / 37.1% / 37.5% | 1.779 | 96,314 | 101,154 | 0.656 | 0.39 | 369 |
| logistic | one dense layer 784 -> 10 (the floor) | **30.9%** ± 0.4 | 30.9% / 31.3% / 30.5% | 2.009 | 7,850 | 7,840 | 0.005 | 3.94 | 3,943 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **22.8%** ± 4.5 | 22.4% / 27.5% / 18.4% | 2.119 | 99,914 | 153,636 | 0.111 | 0.23 | 148 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| cnn | 41.1% | 44.4% | 45.8% | 47.2% | 48.4% | 48.6% | 49.6% | 49.7% | 49.8% |
| mlp-w2 | 36.4% | 39.4% | 41.8% | 42.4% | 43.2% | 44.0% | 44.3% | 44.2% | 44.3% |
| mlp-128 | 37.0% | 39.9% | 41.8% | 42.9% | 43.3% | 43.6% | 43.9% | 44.1% | 44.0% |
| sparc-5 | 30.8% | 32.9% | 33.3% | 35.2% | 35.8% | 36.4% | 37.9% | 37.9% | 37.8% |
| sparc-4 | 30.4% | 32.1% | 32.4% | 35.5% | 35.0% | 36.9% | 36.8% | 37.3% | 37.3% |
| logistic | 29.5% | 30.2% | 30.2% | 30.9% | 30.8% | 30.4% | 30.7% | 30.7% | 30.9% |
| snn-w2 | 10.0% | 10.8% | 12.3% | 12.7% | 14.3% | 18.0% | 19.2% | 22.0% | 22.8% |
