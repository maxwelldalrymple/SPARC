# Benchmark: SPARC-4 norm fashion vs basic networks (2026-11-02 11:14)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **87.3%** ± 0.4 | 87.4% / 87.6% / 87.0% | 0.335 | 99,747 | 99,580 | 0.011 | 0.88 | 877 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **87.2%** ± 0.5 | 87.1% / 86.8% / 87.8% | 0.337 | 101,770 | 101,632 | 0.009 | 0.86 | 858 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **86.6%** ± 0.6 | 86.2% / 86.3% / 87.2% | 0.355 | 20,522 | 337,024 | 0.120 | 4.22 | 257 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **85.9%** ± 0.3 | 86.2% / 86.0% / 85.6% | 0.374 | 24,410 | 24,242 | 0.009 | 3.52 | 3,545 |
| logistic | one dense layer 784 -> 10 (the floor) | **84.5%** ± 0.4 | 84.2% / 85.0% / 84.4% | 0.432 | 7,850 | 7,840 | 0.004 | 10.76 | 10,778 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **82.3%** ± 0.5 | 82.0% / 82.0% / 83.0% | 0.488 | 96,340 | 104,584 | 0.481 | 0.85 | 787 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **80.1%** ± 1.5 | 80.5% / 81.4% / 78.5% | 0.538 | 99,914 | 158,477 | 0.090 | 0.80 | 506 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **77.4%** ± 4.0 | 72.7% / 79.7% / 79.8% | 0.622 | 21,041 | 24,688 | 0.453 | 3.68 | 3,134 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **74.9%** ± 2.1 | 77.1% / 74.9% / 72.9% | 0.675 | 24,578 | 49,429 | 0.079 | 3.05 | 1,516 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **73.5%** ± 3.6 | 69.5% / 76.5% / 74.4% | 0.761 | 21,032 | 24,445 | 0.622 | 3.49 | 3,007 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 85.2% | 86.6% | 87.3% |
| mlp-128 | 85.8% | 86.5% | 87.2% |
| cnn | 83.3% | 85.9% | 86.6% |
| mlp-layout | 82.9% | 85.2% | 85.9% |
| logistic | 83.6% | 84.8% | 84.5% |
| sparc-4 | 81.2% | 82.4% | 82.3% |
| snn-w2 | 79.1% | 78.3% | 80.1% |
| sparc-3 | 71.1% | 75.9% | 77.4% |
| snn-standard | 69.2% | 74.1% | 74.9% |
| sparc-2 | 66.0% | 72.5% | 73.5% |
