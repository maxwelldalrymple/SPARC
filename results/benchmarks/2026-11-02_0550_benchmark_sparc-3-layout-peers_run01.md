# Benchmark: SPARC-3 layout peers vs basic networks (2026-11-02 05:50)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **97.8%** ± 0.4 | 97.4% / 98.1% / 98.0% | 0.070 | 20,522 | 337,024 | 0.162 | 4.77 | 290 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **95.7%** ± 0.3 | 95.5% / 96.0% / 95.5% | 0.146 | 99,747 | 99,580 | 0.012 | 0.96 | 961 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **95.7%** ± 0.2 | 95.7% / 95.9% / 95.5% | 0.155 | 101,770 | 101,632 | 0.012 | 0.94 | 941 |
| mlp-w3 | dense relu net, the same wide layout (100-36-20 -> 10) | **95.0%** ± 0.7 | 95.2% / 95.6% / 94.3% | 0.183 | 83,086 | 82,920 | 0.013 | 1.14 | 1,146 |
| sparc-3-w2 | SPARC-3, wider first layer, two layers: 121-36 (157 neurons) | **94.5%** ± 0.1 | 94.5% / 94.7% / 94.5% | 0.194 | 96,325 | 102,391 | 0.481 | 0.98 | 923 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **93.8%** ± 0.2 | 94.0% / 94.0% / 93.5% | 0.222 | 99,914 | 130,676 | 0.093 | 0.94 | 718 |
| snn-w3 | standard spiking net in the wide layout 100-36-20 (the fair peer for SPARC-3-w3) | **93.2%** ± 0.4 | 92.8% / 93.2% / 93.6% | 0.268 | 83,252 | 127,951 | 0.095 | 1.12 | 728 |
| sparc-3-w3 | SPARC-3, wide first layer: 100-36-20 (156 neurons, fewer than 158) | **93.0%** ± 0.7 | 93.3% / 93.5% / 92.2% | 0.248 | 79,785 | 85,131 | 0.452 | 1.17 | 1,092 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **92.0%** ± 0.9 | 92.2% / 92.8% / 91.0% | 0.281 | 24,410 | 24,242 | 0.014 | 3.77 | 3,794 |
| logistic | one dense layer 784 -> 10 (the floor) | **91.4%** ± 0.2 | 91.2% / 91.3% / 91.7% | 0.336 | 7,850 | 7,840 | 0.006 | 11.65 | 11,660 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **90.8%** ± 0.4 | 90.3% / 90.8% / 91.1% | 0.349 | 21,072 | 24,428 | 0.449 | 4.31 | 3,715 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **90.1%** ± 0.7 | 89.4% / 90.8% / 90.1% | 0.365 | 24,578 | 50,876 | 0.082 | 3.67 | 1,772 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 95.7% | 97.3% | 97.8% |
| mlp-w2 | 92.8% | 94.9% | 95.7% |
| mlp-128 | 93.0% | 94.8% | 95.7% |
| mlp-w3 | 91.8% | 94.1% | 95.0% |
| sparc-3-w2 | 92.3% | 93.6% | 94.5% |
| snn-w2 | 92.1% | 93.2% | 93.8% |
| snn-w3 | 89.4% | 92.3% | 93.2% |
| sparc-3-w3 | 91.2% | 92.6% | 93.0% |
| mlp-layout | 87.7% | 90.9% | 92.0% |
| logistic | 89.5% | 90.8% | 91.4% |
| sparc-3 | 84.9% | 88.9% | 90.8% |
| snn-standard | 86.7% | 89.3% | 90.1% |
