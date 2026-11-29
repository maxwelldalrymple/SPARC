# Benchmark: light-organamnist vs basic networks (2026-11-03 14:36)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s8-light | SPARC-dev-8 as the owner meant distance: no falloff, signals at light speed (every delay one tick) | **88.5%** ± 1.2 | 88.2% / 90.5% / 88.1% / 87.3% / 88.2% | 0.360 | 96,312 | 97,221 | 0.129 | 0.92 | 910 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| s8-light | 80.6% | 86.6% | 88.5% |
