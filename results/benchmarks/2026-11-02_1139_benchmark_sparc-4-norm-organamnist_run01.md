# Benchmark: SPARC-4 norm organamnist vs basic networks (2026-11-02 11:39)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **91.7%** ± 0.6 | 91.1% / 92.2% / 91.8% | 0.268 | 99,784 | 99,616 | 0.011 | 0.92 | 921 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **91.6%** ± 0.5 | 92.0% / 91.0% / 92.0% | 0.272 | 101,899 | 101,760 | 0.008 | 0.90 | 901 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **86.9%** ± 1.3 | 87.7% / 87.6% / 85.5% | 0.384 | 20,587 | 337,088 | 0.106 | 4.22 | 258 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **81.9%** ± 0.9 | 82.0% / 80.9% / 82.7% | 0.524 | 24,436 | 24,267 | 0.009 | 3.35 | 3,374 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **78.1%** ± 1.0 | 77.1% / 79.1% / 77.9% | 0.668 | 96,351 | 104,186 | 0.448 | 0.81 | 749 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **72.5%** ± 2.2 | 70.9% / 71.6% / 75.0% | 0.866 | 99,952 | 157,045 | 0.080 | 0.73 | 462 |
| logistic | one dense layer 784 -> 10 (the floor) | **70.7%** ± 0.3 | 70.5% / 71.0% / 70.5% | 0.879 | 8,635 | 8,624 | 0.004 | 8.18 | 8,194 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **62.8%** ± 1.2 | 61.7% / 64.0% / 62.6% | 1.093 | 21,039 | 24,118 | 0.442 | 2.98 | 2,602 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **59.3%** ± 1.4 | 58.9% / 58.2% / 60.9% | 1.163 | 24,605 | 48,108 | 0.074 | 2.41 | 1,233 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **55.4%** ± 0.8 | 54.5% / 55.6% / 56.0% | 1.325 | 21,029 | 23,752 | 0.661 | 2.63 | 2,332 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 83.9% | 89.8% | 91.7% |
| mlp-128 | 85.0% | 89.9% | 91.6% |
| cnn | 77.1% | 84.5% | 86.9% |
| mlp-layout | 73.4% | 79.1% | 81.9% |
| sparc-4 | 75.1% | 76.3% | 78.1% |
| snn-w2 | 65.3% | 70.4% | 72.5% |
| logistic | 69.4% | 70.5% | 70.7% |
| sparc-3 | 54.6% | 60.1% | 62.8% |
| snn-standard | 56.6% | 58.1% | 59.3% |
| sparc-2 | 47.4% | 54.0% | 55.4% |
