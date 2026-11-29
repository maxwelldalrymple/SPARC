# Benchmark: SPARC-4 centre cifar10 vs basic networks (2026-11-02 14:28)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **46.0%** ± 0.9 | 46.4% / 46.7% / 45.0% | 1.532 | 20,522 | 337,024 | 0.159 | 2.24 | 136 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **42.1%** ± 0.4 | 42.6% / 42.0% / 41.8% | 1.679 | 101,770 | 101,632 | 0.011 | 0.41 | 415 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **41.5%** ± 0.2 | 41.8% / 41.4% / 41.5% | 1.669 | 99,747 | 99,580 | 0.014 | 0.42 | 417 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **35.4%** ± 0.8 | 34.9% / 35.0% / 36.3% | 1.801 | 24,410 | 24,242 | 0.011 | 1.45 | 1,461 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **31.7%** ± 1.9 | 29.9% / 33.7% / 31.5% | 1.921 | 96,311 | 101,495 | 0.617 | 0.33 | 312 |
| logistic | one dense layer 784 -> 10 (the floor) | **30.3%** ± 0.7 | 30.2% / 29.6% / 31.0% | 2.022 | 7,850 | 7,840 | 0.005 | 3.86 | 3,863 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **27.2%** ± 1.1 | 25.9% / 27.9% / 27.8% | 2.033 | 21,033 | 23,629 | 0.561 | 1.29 | 1,150 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **24.6%** ± 2.8 | 21.4% / 26.9% / 25.3% | 2.075 | 24,578 | 41,545 | 0.095 | 1.00 | 591 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **19.9%** ± 1.1 | 20.0% / 21.1% / 18.8% | 2.153 | 21,010 | 23,263 | 0.783 | 0.95 | 857 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **13.6%** ± 4.3 | 12.5% / 18.2% / 9.9% | 2.246 | 99,914 | 152,007 | 0.111 | 0.14 | 89 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 41.0% | 44.4% | 46.0% |
| mlp-128 | 37.4% | 40.0% | 42.1% |
| mlp-w2 | 36.5% | 39.2% | 41.5% |
| mlp-layout | 30.0% | 33.7% | 35.4% |
| sparc-4 | 31.4% | 32.1% | 31.7% |
| logistic | 29.6% | 30.0% | 30.3% |
| sparc-3 | 21.1% | 25.3% | 27.2% |
| snn-standard | 19.9% | 22.3% | 24.6% |
| sparc-2 | 18.9% | 20.8% | 19.9% |
| snn-w2 | 11.8% | 12.2% | 13.6% |
