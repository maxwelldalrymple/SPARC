# Benchmark: SPARC-3 experiments full vs basic networks (2026-11-02 04:16)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **97.8%** ± 0.4 | 97.4% / 98.1% / 98.0% | 0.070 | 20,522 | 337,024 | 0.162 | 4.77 | 290 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **95.7%** ± 0.2 | 95.7% / 95.9% / 95.5% | 0.155 | 101,770 | 101,632 | 0.012 | 0.94 | 941 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **92.0%** ± 0.9 | 92.2% / 92.8% / 91.0% | 0.281 | 24,410 | 24,242 | 0.014 | 3.77 | 3,794 |
| logistic | one dense layer 784 -> 10 (the floor) | **91.4%** ± 0.2 | 91.2% / 91.3% / 91.7% | 0.336 | 7,850 | 7,840 | 0.006 | 11.65 | 11,660 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **90.8%** ± 0.6 | 90.8% / 91.3% / 90.1% | 0.345 | 24,578 | 49,213 | 0.779 | 3.69 | 1,844 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **89.6%** ± 0.9 | 88.6% / 89.8% / 90.2% | 0.357 | 21,072 | 24,257 | 0.991 | 4.25 | 3,692 |
| sparc-3-long | SPARC-3 looking at each image for 120 ms instead of 60 | **89.4%** ± 0.5 | 88.9% / 90.0% / 89.3% | 0.375 | 21,029 | 27,633 | 1.920 | 4.25 | 3,236 |
| sparc-static | SPARC neurons frozen in place, no rewiring | **88.4%** ± 1.1 | 89.6% / 88.0% / 87.5% | 0.443 | 20,966 | 23,426 | 1.032 | 4.22 | 3,773 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **87.8%** ± 1.7 | 89.6% / 86.4% / 87.2% | 0.458 | 21,052 | 23,518 | 0.943 | 4.17 | 3,731 |
| SPARC-3 experiments full | SPARC, full model | **77.3%** ± 3.5 | 76.3% / 81.2% / 74.4% | 0.762 | 22,397 | 35,685 | 1.428 | 3.45 | 2,167 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 95.7% | 97.3% | 97.8% |
| mlp-128 | 93.0% | 94.8% | 95.7% |
| mlp-layout | 87.7% | 90.9% | 92.0% |
| logistic | 89.5% | 90.8% | 91.4% |
| snn-standard | 89.2% | 88.8% | 90.8% |
| sparc-3 | 84.0% | 88.9% | 89.6% |
| sparc-3-long | 86.8% | 89.6% | 89.4% |
| sparc-static | 78.3% | 84.8% | 88.4% |
| sparc-2 | 79.0% | 86.1% | 87.8% |
| SPARC-3 experiments full | 72.0% | 78.4% | 77.3% |
