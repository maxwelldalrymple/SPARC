# Benchmark: SPARC-4 centre fashion vs basic networks (2026-11-02 13:40)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **87.4%** ± 0.1 | 87.4% / 87.5% / 87.2% | 0.342 | 99,747 | 99,580 | 0.013 | 0.88 | 877 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **87.2%** ± 0.4 | 87.6% / 87.2% / 86.9% | 0.340 | 101,770 | 101,632 | 0.011 | 0.86 | 858 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **85.9%** ± 0.6 | 85.2% / 86.3% / 86.1% | 0.382 | 24,410 | 24,242 | 0.010 | 3.52 | 3,542 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **85.1%** ± 0.8 | 84.4% / 85.0% / 85.9% | 0.401 | 20,522 | 337,024 | 0.151 | 4.15 | 252 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **84.6%** ± 0.4 | 84.2% / 84.9% / 84.8% | 0.426 | 96,308 | 101,939 | 0.571 | 0.88 | 830 |
| logistic | one dense layer 784 -> 10 (the floor) | **84.6%** ± 0.3 | 84.5% / 85.0% / 84.3% | 0.429 | 7,850 | 7,840 | 0.005 | 10.77 | 10,789 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **83.3%** ± 0.6 | 82.7% / 83.7% / 83.7% | 0.474 | 99,914 | 149,669 | 0.108 | 0.83 | 557 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **80.8%** ± 1.7 | 78.8% / 81.6% / 81.9% | 0.557 | 21,025 | 23,982 | 0.542 | 3.84 | 3,368 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **78.9%** ± 0.7 | 78.1% / 79.0% / 79.6% | 0.591 | 24,578 | 46,640 | 0.093 | 3.21 | 1,692 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **76.7%** ± 0.7 | 77.5% / 76.0% / 76.6% | 0.652 | 21,005 | 23,776 | 0.847 | 3.65 | 3,227 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 85.0% | 86.3% | 87.4% |
| mlp-128 | 85.5% | 86.1% | 87.2% |
| mlp-layout | 82.2% | 85.1% | 85.9% |
| cnn | 80.0% | 83.7% | 85.1% |
| sparc-4 | 82.8% | 83.9% | 84.6% |
| logistic | 82.4% | 83.8% | 84.6% |
| snn-w2 | 80.6% | 81.1% | 83.3% |
| sparc-3 | 75.1% | 77.8% | 80.8% |
| snn-standard | 75.9% | 78.2% | 78.9% |
| sparc-2 | 70.7% | 73.2% | 76.7% |
