# Benchmark: ticks-mnist vs basic networks (2026-11-03 15:47)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s9-w20 | SPARC-dev-9 looking at each image for 20 ms instead of 30 (a third less simulation) | **97.0%** ± 0.2 | 97.2% / 96.7% / 97.1% / 96.8% / 97.1% | 0.115 | 97,534 | 97,806 | 0.107 | 0.99 | 991 |
| s9-w25 | SPARC-dev-9 looking at each image for 25 ms instead of 30 | **96.9%** ± 0.2 | 97.2% / 96.9% / 97.1% / 96.7% / 96.8% | 0.116 | 97,532 | 98,360 | 0.107 | 0.99 | 986 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s9-w20 | 94.1% | 95.2% | 95.8% | 96.4% | 96.7% | 96.9% | 96.9% | 96.9% | 97.0% |
| s9-w25 | 94.6% | 95.5% | 96.0% | 96.2% | 96.6% | 96.9% | 96.9% | 97.0% | 96.9% |
