# Benchmark: ticks-kmnist vs basic networks (2026-11-03 15:50)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s9-w25 | SPARC-dev-9 looking at each image for 25 ms instead of 30 | **94.1%** ± 0.3 | 94.2% / 94.0% / 94.2% / 93.6% / 94.3% | 0.229 | 97,546 | 99,044 | 0.118 | 0.96 | 950 |
| s9-w20 | SPARC-dev-9 looking at each image for 20 ms instead of 30 (a third less simulation) | **93.9%** ± 0.3 | 94.1% / 93.8% / 93.9% / 93.4% / 94.3% | 0.232 | 97,550 | 98,336 | 0.118 | 0.96 | 955 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s9-w25 | 89.7% | 91.8% | 92.6% | 93.2% | 93.5% | 93.9% | 94.2% | 94.0% | 94.1% |
| s9-w20 | 89.7% | 91.9% | 92.9% | 92.9% | 93.5% | 93.8% | 93.9% | 94.0% | 93.9% |
