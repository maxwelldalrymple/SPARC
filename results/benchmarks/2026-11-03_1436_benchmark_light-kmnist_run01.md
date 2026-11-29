# Benchmark: light-kmnist vs basic networks (2026-11-03 14:36)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s8-light | SPARC-dev-8 as the owner meant distance: no falloff, signals at light speed (every delay one tick) | **91.9%** ± 0.3 | 92.0% / 92.0% / 91.5% / 91.7% / 92.3% | 0.294 | 96,282 | 97,354 | 0.124 | 0.95 | 944 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| s8-light | 89.5% | 90.7% | 91.9% |
