# Benchmark: ticks-organamnist vs basic networks (2026-11-03 15:51)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s9-w20 | SPARC-dev-9 looking at each image for 20 ms instead of 30 (a third less simulation) | **94.4%** ± 0.5 | 94.7% / 93.9% / 94.8% / 93.8% / 95.0% | 0.193 | 97,591 | 98,033 | 0.130 | 0.97 | 963 |
| s9-w25 | SPARC-dev-9 looking at each image for 25 ms instead of 30 | **94.2%** ± 0.4 | 94.4% / 94.0% / 94.0% / 93.8% / 94.8% | 0.194 | 97,582 | 98,766 | 0.126 | 0.97 | 954 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s9-w20 | 81.6% | 87.8% | 90.2% | 91.8% | 93.3% | 93.9% | 94.3% | 94.4% | 94.4% |
| s9-w25 | 82.0% | 88.0% | 90.6% | 92.2% | 93.3% | 94.0% | 94.2% | 94.4% | 94.2% |
