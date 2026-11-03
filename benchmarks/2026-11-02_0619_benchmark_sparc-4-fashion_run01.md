# Benchmark: SPARC-4 fashion vs basic networks (2026-11-02 06:19)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **86.3%** ± 0.4 | 85.8% / 86.5% / 86.6% | 0.380 | 101,770 | 101,632 | 0.009 | 0.85 | 849 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **86.3%** ± 0.1 | 86.4% / 86.4% / 86.2% | 0.376 | 99,747 | 99,580 | 0.011 | 0.87 | 866 |
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **85.0%** ± 1.0 | 85.8% / 84.0% / 85.3% | 0.401 | 20,522 | 337,024 | 0.117 | 4.14 | 252 |
| logistic | one dense layer 784 -> 10 (the floor) | **84.5%** ± 0.2 | 84.4% / 84.3% / 84.7% | 0.448 | 7,850 | 7,840 | 0.004 | 10.76 | 10,774 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **83.5%** ± 1.1 | 84.7% / 82.5% / 83.4% | 0.456 | 24,410 | 24,242 | 0.010 | 3.42 | 3,444 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **82.1%** ± 2.4 | 83.7% / 79.4% / 83.3% | 0.478 | 96,348 | 104,906 | 0.476 | 0.85 | 783 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **78.7%** ± 2.3 | 76.0% / 80.0% / 80.1% | 0.594 | 21,074 | 25,121 | 0.457 | 3.73 | 3,133 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **78.0%** ± 1.4 | 77.0% / 79.5% / 77.4% | 0.635 | 99,914 | 162,450 | 0.084 | 0.78 | 480 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **74.7%** ± 3.2 | 77.5% / 75.6% / 71.2% | 0.684 | 24,578 | 51,298 | 0.074 | 3.04 | 1,457 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **72.4%** ± 1.5 | 70.7% / 73.7% / 72.9% | 0.788 | 21,054 | 24,793 | 0.639 | 3.44 | 2,920 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-128 | 83.9% | 85.1% | 86.3% |
| mlp-w2 | 83.6% | 85.0% | 86.3% |
| cnn | 81.0% | 84.8% | 85.0% |
| logistic | 81.9% | 83.5% | 84.5% |
| mlp-layout | 79.0% | 82.0% | 83.5% |
| sparc-4 | 80.0% | 82.2% | 82.1% |
| sparc-3 | 69.0% | 77.6% | 78.7% |
| snn-w2 | 76.0% | 78.7% | 78.0% |
| snn-standard | 72.0% | 74.4% | 74.7% |
| sparc-2 | 55.2% | 67.8% | 72.4% |
