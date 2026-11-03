# Benchmark: SPARC-4 norm kmnist vs basic networks (2026-11-02 11:26)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **96.5%** ± 0.3 | 96.8% / 96.3% / 96.5% | 0.117 | 20,522 | 337,024 | 0.118 | 4.70 | 286 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **93.9%** ± 0.7 | 94.6% / 93.8% / 93.2% | 0.201 | 101,770 | 101,632 | 0.010 | 0.92 | 924 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **93.6%** ± 0.3 | 93.8% / 93.7% / 93.3% | 0.211 | 99,747 | 99,580 | 0.011 | 0.94 | 940 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **89.5%** ± 0.5 | 89.6% / 89.8% / 88.9% | 0.342 | 24,410 | 24,242 | 0.009 | 3.67 | 3,691 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **87.7%** ± 0.6 | 87.8% / 88.2% / 87.1% | 0.395 | 96,337 | 104,010 | 0.472 | 0.91 | 843 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **86.5%** ± 0.7 | 85.9% / 86.2% / 87.2% | 0.463 | 99,914 | 156,715 | 0.092 | 0.87 | 552 |
| logistic | one dense layer 784 -> 10 (the floor) | **81.5%** ± 0.5 | 81.5% / 82.1% / 81.1% | 0.619 | 7,850 | 7,840 | 0.004 | 10.39 | 10,402 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **77.9%** ± 0.4 | 77.8% / 78.3% / 77.5% | 0.736 | 21,033 | 24,255 | 0.454 | 3.70 | 3,212 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **76.8%** ± 1.4 | 76.2% / 78.3% / 75.6% | 0.755 | 24,578 | 46,424 | 0.077 | 3.12 | 1,653 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **73.7%** ± 2.6 | 76.6% / 73.0% / 71.5% | 0.902 | 21,013 | 23,786 | 0.611 | 3.51 | 3,100 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 92.5% | 95.5% | 96.5% |
| mlp-128 | 91.9% | 93.6% | 93.9% |
| mlp-w2 | 91.3% | 93.5% | 93.6% |
| mlp-layout | 86.0% | 88.7% | 89.5% |
| sparc-4 | 85.6% | 86.2% | 87.7% |
| snn-w2 | 82.2% | 84.2% | 86.5% |
| logistic | 81.5% | 81.1% | 81.5% |
| sparc-3 | 71.9% | 75.4% | 77.9% |
| snn-standard | 69.9% | 75.5% | 76.8% |
| sparc-2 | 62.9% | 70.9% | 73.7% |
