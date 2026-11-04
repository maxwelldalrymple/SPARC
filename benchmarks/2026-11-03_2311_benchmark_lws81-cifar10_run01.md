# Benchmark: lws81-cifar10 vs basic networks (2026-11-03 23:11)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-lw-static | 81 frozen fields with each neuron learning its own field width (no movement) | **41.8%** ± 1.0 | 40.2% / 42.1% / 41.9% / 42.9% / 41.8% | 1.642 | 65,361 | 64,957 | 0.086 | 0.64 | 643 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-lw-static | 32.5% | 36.1% | 38.7% | 39.2% | 40.2% | 41.2% | 41.5% | 41.6% | 41.8% |
