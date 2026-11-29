# Benchmark: SPARC-4 cifar10 vs basic networks (2026-11-02 06:57)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **42.8%** ± 1.3 | 42.2% / 44.2% / 41.9% | 1.594 | 20,522 | 337,024 | 0.132 | 2.09 | 127 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **32.8%** ± 0.3 | 32.6% / 32.6% / 33.1% | 1.890 | 99,747 | 99,580 | 0.011 | 0.33 | 329 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **32.1%** ± 1.0 | 31.6% / 33.2% / 31.4% | 1.890 | 101,770 | 101,632 | 0.009 | 0.32 | 316 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **27.6%** ± 1.1 | 26.2% / 28.1% / 28.3% | 1.993 | 24,410 | 24,242 | 0.010 | 1.13 | 1,136 |
| logistic | one dense layer 784 -> 10 (the floor) | **25.8%** ± 1.3 | 25.4% / 24.9% / 27.3% | 2.071 | 7,850 | 7,840 | 0.004 | 3.29 | 3,293 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **18.7%** ± 1.3 | 19.7% / 17.2% / 19.3% | 2.231 | 96,429 | 108,618 | 0.486 | 0.19 | 172 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **12.9%** ± 1.4 | 11.5% / 14.2% / 13.0% | 2.291 | 21,079 | 28,339 | 0.623 | 0.61 | 456 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **12.1%** ± 2.3 | 10.8% / 10.8% / 14.8% | 2.279 | 21,080 | 29,602 | 0.463 | 0.58 | 410 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **9.9%** ± 0.0 | 9.9% / 9.9% / 9.9% | 2.303 | 99,914 | 227,972 | 0.085 | 0.10 | 43 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **9.9%** ± 0.0 | 9.9% / 9.9% / 9.9% | 2.303 | 24,578 | 141,648 | 0.076 | 0.40 | 70 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 37.0% | 40.5% | 42.8% |
| mlp-w2 | 27.5% | 31.6% | 32.8% |
| mlp-128 | 29.0% | 31.7% | 32.1% |
| mlp-layout | 23.1% | 25.4% | 27.6% |
| logistic | 26.6% | 28.4% | 25.8% |
| sparc-4 | 15.4% | 17.9% | 18.7% |
| sparc-2 | 9.7% | 12.3% | 12.9% |
| sparc-3 | 9.8% | 11.6% | 12.1% |
| snn-w2 | 9.9% | 9.9% | 9.9% |
| snn-standard | 9.9% | 9.9% | 9.9% |
