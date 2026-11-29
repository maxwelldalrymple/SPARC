# Benchmark: SPARC-4 centre mnist vs basic networks (2026-11-02 13:25)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **98.2%** ± 0.2 | 98.4% / 98.0% / 98.2% | 0.063 | 20,522 | 337,024 | 0.152 | 4.79 | 291 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **96.5%** ± 0.3 | 96.5% / 96.8% / 96.2% | 0.117 | 101,770 | 101,632 | 0.012 | 0.95 | 949 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **96.4%** ± 0.3 | 96.5% / 96.6% / 96.0% | 0.118 | 99,747 | 99,580 | 0.013 | 0.97 | 968 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **94.9%** ± 0.4 | 95.2% / 95.0% / 94.5% | 0.185 | 96,299 | 100,048 | 0.586 | 0.99 | 948 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **94.3%** ± 0.4 | 94.7% / 94.2% / 94.0% | 0.212 | 99,914 | 136,430 | 0.104 | 0.94 | 691 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **94.0%** ± 0.6 | 93.8% / 94.7% / 93.5% | 0.201 | 24,410 | 24,242 | 0.010 | 3.85 | 3,876 |
| logistic | one dense layer 784 -> 10 (the floor) | **91.3%** ± 0.1 | 91.2% / 91.3% / 91.2% | 0.340 | 7,850 | 7,840 | 0.005 | 11.63 | 11,641 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **91.0%** ± 0.3 | 91.0% / 91.3% / 90.8% | 0.338 | 24,578 | 46,377 | 0.088 | 3.70 | 1,963 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **90.7%** ± 0.2 | 90.6% / 90.8% / 90.5% | 0.342 | 21,011 | 23,351 | 0.537 | 4.32 | 3,883 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **88.2%** ± 1.6 | 89.8% / 86.7% / 87.9% | 0.429 | 21,005 | 22,900 | 0.746 | 4.20 | 3,850 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 96.4% | 97.7% | 98.2% |
| mlp-128 | 94.8% | 96.0% | 96.5% |
| mlp-w2 | 94.6% | 95.8% | 96.4% |
| sparc-4 | 93.5% | 94.5% | 94.9% |
| snn-w2 | 92.7% | 93.7% | 94.3% |
| mlp-layout | 90.8% | 93.0% | 94.0% |
| logistic | 89.5% | 90.8% | 91.3% |
| snn-standard | 88.7% | 91.2% | 91.0% |
| sparc-3 | 88.1% | 90.2% | 90.7% |
| sparc-2 | 83.2% | 86.9% | 88.2% |
