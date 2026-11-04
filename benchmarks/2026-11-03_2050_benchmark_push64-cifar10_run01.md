# Benchmark: push64-cifar10 vs basic networks (2026-11-03 20:50)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s11-push64 | SPARC-dev-11 with the error pushing neurons 64x as hard (fields actually move: ~7 pixels) | **39.5%** ± 0.5 | 39.6% / 40.1% / 38.9% / 39.3% / 39.7% | 1.684 | 97,810 | 97,024 | 0.109 | 0.40 | 407 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s11-push64 | 30.6% | 34.9% | 35.8% | 36.8% | 37.3% | 38.4% | 39.1% | 39.1% | 39.5% |
