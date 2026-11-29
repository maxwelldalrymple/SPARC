# Benchmark: SPARC-4 organamnist vs basic networks (2026-11-02 06:44)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **81.6%** ± 1.4 | 81.5% / 83.0% / 80.2% | 0.539 | 20,587 | 337,088 | 0.117 | 3.96 | 242 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **77.7%** ± 1.4 | 78.3% / 78.7% / 76.0% | 0.661 | 99,784 | 99,616 | 0.011 | 0.78 | 780 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **77.3%** ± 0.8 | 78.0% / 77.5% / 76.5% | 0.661 | 101,899 | 101,760 | 0.009 | 0.76 | 760 |
| logistic | one dense layer 784 -> 10 (the floor) | **67.2%** ± 0.0 | 67.2% / 67.2% / 67.2% | 0.981 | 8,635 | 8,624 | 0.004 | 7.78 | 7,794 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **66.6%** ± 1.4 | 68.2% / 65.9% / 65.7% | 0.923 | 24,436 | 24,267 | 0.010 | 2.73 | 2,744 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **60.3%** ± 7.0 | 52.5% / 62.3% / 66.1% | 1.157 | 96,414 | 106,480 | 0.472 | 0.63 | 566 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **50.8%** ± 6.2 | 55.0% / 53.7% / 43.8% | 1.339 | 21,077 | 26,929 | 0.472 | 2.41 | 1,887 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **39.5%** ± 3.6 | 41.4% / 35.4% / 41.9% | 1.644 | 24,605 | 65,380 | 0.079 | 1.61 | 605 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **33.8%** ± 9.5 | 43.3% / 33.7% / 24.3% | 1.728 | 21,081 | 27,035 | 0.692 | 1.60 | 1,250 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **24.6%** ± 11.8 | 37.2% / 22.9% / 13.8% | 1.977 | 99,952 | 207,632 | 0.082 | 0.25 | 119 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 72.0% | 77.5% | 81.6% |
| mlp-w2 | 68.2% | 74.3% | 77.7% |
| mlp-128 | 69.7% | 74.4% | 77.3% |
| logistic | 63.8% | 65.3% | 67.2% |
| mlp-layout | 56.4% | 61.8% | 66.6% |
| sparc-4 | 57.7% | 63.1% | 60.3% |
| sparc-3 | 41.7% | 46.4% | 50.8% |
| snn-standard | 30.5% | 38.6% | 39.5% |
| sparc-2 | 32.9% | 36.2% | 33.8% |
| snn-w2 | 28.4% | 25.5% | 24.6% |
