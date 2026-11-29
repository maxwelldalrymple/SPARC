# Benchmark: lw81-cifar10 vs basic networks (2026-11-03 22:53)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-lw | 81 moving fields (dev-11 rules) with each neuron learning its own field width | **41.0%** ± 0.6 | 41.1% / 41.3% / 40.9% / 41.7% / 40.1% | 1.643 | 65,573 | 65,412 | 0.096 | 0.63 | 627 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-lw | 32.1% | 36.5% | 37.8% | 39.2% | 39.2% | 40.6% | 40.5% | 41.1% | 41.0% |
