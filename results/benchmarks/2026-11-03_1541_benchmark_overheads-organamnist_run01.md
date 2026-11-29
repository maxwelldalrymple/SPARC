# Benchmark: overheads-organamnist vs basic networks (2026-11-03 15:41)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| sparc-9 | SPARC-dev-9: SPARC-dev-8 with light-speed distance (no falloff), 50% starting connections, 9 epochs, cooling rate | **94.6%** ± 0.7 | 94.6% / 94.5% / 95.0% / 93.7% / 95.5% | 0.187 | 97,573 | 99,387 | 0.131 | 0.97 | 952 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| sparc-9 | 82.2% | 88.5% | 90.5% | 91.8% | 93.2% | 94.2% | 94.3% | 94.7% | 94.6% |
