# Benchmark: SPARC-4 norm cifar10 vs basic networks (2026-11-02 11:51)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **49.4%** ± 0.3 | 49.2% / 49.7% / 49.1% | 1.443 | 20,522 | 337,024 | 0.107 | 2.41 | 146 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **41.6%** ± 0.7 | 40.8% / 41.9% / 42.1% | 1.677 | 99,747 | 99,580 | 0.011 | 0.42 | 418 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **41.0%** ± 0.9 | 40.0% / 41.3% / 41.6% | 1.692 | 101,770 | 101,632 | 0.009 | 0.40 | 403 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **36.9%** ± 0.8 | 37.2% / 36.0% / 37.6% | 1.773 | 24,410 | 24,242 | 0.009 | 1.51 | 1,524 |
| logistic | one dense layer 784 -> 10 (the floor) | **28.2%** ± 1.3 | 27.1% / 27.9% / 29.6% | 2.077 | 7,850 | 7,840 | 0.004 | 3.59 | 3,599 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **27.7%** ± 2.2 | 25.2% / 29.2% / 28.8% | 2.045 | 96,347 | 104,802 | 0.438 | 0.29 | 265 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **23.7%** ± 0.3 | 23.4% / 23.8% / 24.0% | 2.095 | 21,041 | 24,312 | 0.424 | 1.13 | 976 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **20.8%** ± 0.9 | 19.8% / 21.5% / 21.2% | 2.146 | 24,578 | 47,573 | 0.071 | 0.85 | 438 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **19.4%** ± 1.5 | 17.7% / 20.7% / 19.7% | 2.172 | 21,038 | 24,229 | 0.584 | 0.92 | 799 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **12.5%** ± 4.4 | 9.9% / 17.6% / 9.9% | 2.272 | 99,914 | 160,728 | 0.083 | 0.12 | 78 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 42.8% | 47.0% | 49.4% |
| mlp-w2 | 37.0% | 40.0% | 41.6% |
| mlp-128 | 38.1% | 40.8% | 41.0% |
| mlp-layout | 32.6% | 34.9% | 36.9% |
| logistic | 28.2% | 26.8% | 28.2% |
| sparc-4 | 25.8% | 27.3% | 27.7% |
| sparc-3 | 19.0% | 22.8% | 23.7% |
| snn-standard | 17.7% | 19.6% | 20.8% |
| sparc-2 | 17.8% | 17.9% | 19.4% |
| snn-w2 | 10.9% | 12.4% | 12.5% |
