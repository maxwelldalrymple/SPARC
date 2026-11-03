# Benchmark: SPARC-4 kmnist vs basic networks (2026-11-02 06:31)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **95.2%** ± 0.6 | 94.9% / 96.0% / 94.8% | 0.162 | 20,522 | 337,024 | 0.115 | 4.64 | 283 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **92.6%** ± 0.5 | 93.0% / 92.8% / 92.0% | 0.237 | 99,747 | 99,580 | 0.011 | 0.93 | 930 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **92.4%** ± 0.4 | 92.5% / 92.8% / 92.0% | 0.243 | 101,770 | 101,632 | 0.009 | 0.91 | 909 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **89.3%** ± 0.2 | 89.2% / 89.1% / 89.5% | 0.352 | 96,345 | 103,822 | 0.495 | 0.93 | 860 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **88.9%** ± 0.5 | 89.3% / 88.4% / 89.0% | 0.385 | 99,914 | 130,720 | 0.086 | 0.89 | 680 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **87.2%** ± 0.9 | 86.6% / 86.8% / 88.1% | 0.416 | 24,410 | 24,242 | 0.010 | 3.57 | 3,596 |
| logistic | one dense layer 784 -> 10 (the floor) | **81.5%** ± 0.4 | 81.9% / 81.7% / 81.1% | 0.612 | 7,850 | 7,840 | 0.004 | 10.39 | 10,402 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **80.8%** ± 1.1 | 81.1% / 81.8% / 79.6% | 0.656 | 21,074 | 24,699 | 0.456 | 3.84 | 3,273 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **77.8%** ± 0.3 | 78.0% / 77.5% / 78.0% | 0.725 | 24,578 | 47,119 | 0.074 | 3.17 | 1,651 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **73.4%** ± 1.6 | 73.9% / 74.8% / 71.6% | 0.867 | 21,053 | 23,714 | 0.632 | 3.49 | 3,096 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 89.8% | 93.5% | 95.2% |
| mlp-w2 | 87.7% | 91.2% | 92.6% |
| mlp-128 | 88.1% | 91.3% | 92.4% |
| sparc-4 | 87.2% | 88.6% | 89.3% |
| snn-w2 | 83.7% | 87.2% | 88.9% |
| mlp-layout | 80.6% | 85.4% | 87.2% |
| logistic | 80.5% | 81.2% | 81.5% |
| sparc-3 | 72.5% | 77.9% | 80.8% |
| snn-standard | 73.2% | 75.6% | 77.8% |
| sparc-2 | 61.5% | 70.9% | 73.4% |
