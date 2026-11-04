# Benchmark: push64-fashion vs basic networks (2026-11-03 20:47)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s11-push64 | SPARC-dev-11 with the error pushing neurons 64x as hard (fields actually move: ~7 pixels) | **87.4%** ± 0.4 | 86.8% / 87.5% / 87.7% / 87.4% / 87.5% | 0.348 | 97,820 | 97,754 | 0.119 | 0.89 | 894 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s11-push64 | 82.1% | 84.5% | 85.8% | 86.4% | 86.9% | 87.0% | 87.3% | 87.2% | 87.4% |
