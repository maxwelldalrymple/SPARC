# Benchmark: push64-organamnist vs basic networks (2026-11-03 20:49)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s11-push64 | SPARC-dev-11 with the error pushing neurons 64x as hard (fields actually move: ~7 pixels) | **86.6%** ± 0.2 | 86.2% / 86.6% / 86.8% / 86.7% / 86.7% | 0.401 | 97,827 | 97,618 | 0.122 | 0.89 | 887 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s11-push64 | 74.8% | 79.7% | 82.1% | 83.5% | 84.3% | 85.5% | 86.3% | 86.4% | 86.6% |
