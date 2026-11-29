# Benchmark: combo-cifar10 vs basic networks (2026-11-03 14:49)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **44.3%** ± 0.8 | 44.2% / 44.7% / 44.0% / 43.1% / 45.3% | 1.583 | 99,747 | 99,580 | 0.012 | 0.44 | 445 |
| s8-light-d50-long | SPARC-dev-8 with light-speed distance, 50% starting connections, 9 epochs, cooling rate | **41.8%** ± 1.5 | 42.2% / 39.6% / 41.4% / 41.8% / 43.9% | 1.649 | 97,538 | 98,702 | 0.184 | 0.43 | 424 |
| s8-light-long | SPARC-dev-8 with light-speed distance, trained 9 epochs with a cooling learning rate | **39.3%** ± 0.2 | 39.3% / 39.5% / 39.5% / 38.9% / 39.5% | 1.702 | 96,281 | 96,884 | 0.150 | 0.41 | 406 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | 36.2% | 39.4% | 41.6% | 42.3% | 43.0% | 44.0% | 44.3% | 44.1% | 44.3% |
| s8-light-d50-long | 33.0% | 35.6% | 38.1% | 39.1% | 40.1% | 40.9% | 41.9% | 41.6% | 41.8% |
| s8-light-long | 32.7% | 35.2% | 36.7% | 38.0% | 38.6% | 39.7% | 40.0% | 39.5% | 39.3% |
