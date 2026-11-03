# Benchmark: SPARC-4 centre organamnist vs basic networks (2026-11-02 14:12)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **90.0%** ± 0.4 | 90.4% / 89.6% / 90.1% | 0.325 | 101,899 | 101,760 | 0.012 | 0.88 | 885 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **89.8%** ± 0.5 | 90.0% / 89.2% / 90.2% | 0.315 | 99,784 | 99,616 | 0.015 | 0.90 | 902 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **84.0%** ± 0.9 | 84.8% / 84.2% / 83.0% | 0.470 | 20,587 | 337,088 | 0.159 | 4.08 | 249 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **83.9%** ± 1.0 | 84.8% / 82.8% / 84.0% | 0.480 | 96,319 | 101,182 | 0.570 | 0.87 | 829 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **81.8%** ± 0.7 | 82.1% / 82.3% / 81.0% | 0.561 | 99,952 | 140,572 | 0.105 | 0.82 | 582 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **80.0%** ± 0.9 | 80.2% / 79.0% / 80.8% | 0.587 | 24,436 | 24,267 | 0.011 | 3.27 | 3,297 |
| logistic | one dense layer 784 -> 10 (the floor) | **70.2%** ± 0.2 | 70.3% / 70.3% / 70.0% | 0.920 | 8,635 | 8,624 | 0.005 | 8.13 | 8,142 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **70.1%** ± 1.6 | 68.8% / 71.8% / 69.7% | 0.888 | 24,605 | 44,936 | 0.100 | 2.85 | 1,559 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **69.2%** ± 0.4 | 69.1% / 69.5% / 68.8% | 0.915 | 21,026 | 23,543 | 0.589 | 3.29 | 2,937 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **60.2%** ± 3.0 | 60.5% / 57.0% / 63.0% | 1.161 | 21,009 | 22,936 | 0.857 | 2.86 | 2,624 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-128 | 81.1% | 87.4% | 90.0% |
| mlp-w2 | 80.3% | 87.1% | 89.8% |
| cnn | 72.0% | 80.6% | 84.0% |
| sparc-4 | 79.5% | 81.6% | 83.9% |
| snn-w2 | 76.4% | 79.0% | 81.8% |
| mlp-layout | 68.9% | 76.7% | 80.0% |
| logistic | 67.4% | 69.5% | 70.2% |
| snn-standard | 62.0% | 67.8% | 70.1% |
| sparc-3 | 58.4% | 67.1% | 69.2% |
| sparc-2 | 50.8% | 59.4% | 60.2% |
