# Benchmark: SPARC-4 centre kmnist vs basic networks (2026-11-02 13:56)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **95.8%** ± 0.2 | 95.6% / 95.9% / 95.8% | 0.144 | 20,522 | 337,024 | 0.162 | 4.67 | 284 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **93.8%** ± 0.4 | 94.0% / 94.1% / 93.4% | 0.204 | 101,770 | 101,632 | 0.012 | 0.92 | 923 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **93.6%** ± 0.2 | 93.4% / 93.7% / 93.8% | 0.208 | 99,747 | 99,580 | 0.015 | 0.94 | 940 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **90.2%** ± 0.6 | 89.8% / 90.8% / 90.1% | 0.336 | 96,302 | 101,168 | 0.600 | 0.94 | 892 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **89.2%** ± 0.4 | 89.5% / 89.2% / 88.8% | 0.360 | 24,410 | 24,242 | 0.011 | 3.65 | 3,680 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **89.0%** ± 0.6 | 88.8% / 89.6% / 88.5% | 0.395 | 99,914 | 144,440 | 0.106 | 0.89 | 616 |
| logistic | one dense layer 784 -> 10 (the floor) | **81.6%** ± 0.0 | 81.6% / 81.5% / 81.6% | 0.599 | 7,850 | 7,840 | 0.006 | 10.39 | 10,406 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **81.3%** ± 1.7 | 83.2% / 80.8% / 80.0% | 0.609 | 24,578 | 44,802 | 0.094 | 3.31 | 1,815 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **80.9%** ± 1.4 | 79.2% / 81.4% / 82.0% | 0.625 | 21,019 | 23,472 | 0.558 | 3.85 | 3,446 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **77.1%** ± 1.6 | 78.9% / 75.6% / 76.8% | 0.779 | 21,005 | 23,235 | 0.778 | 3.67 | 3,320 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 90.8% | 94.2% | 95.8% |
| mlp-128 | 90.8% | 92.8% | 93.8% |
| mlp-w2 | 90.8% | 93.1% | 93.6% |
| sparc-4 | 88.2% | 90.0% | 90.2% |
| mlp-layout | 84.4% | 88.0% | 89.2% |
| snn-w2 | 86.8% | 87.7% | 89.0% |
| logistic | 80.5% | 81.5% | 81.6% |
| snn-standard | 76.5% | 78.7% | 81.3% |
| sparc-3 | 75.0% | 79.4% | 80.9% |
| sparc-2 | 69.1% | 75.6% | 77.1% |
