# Benchmark: ticks-cifar10 vs basic networks (2026-11-03 15:53)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s9-w20 | SPARC-dev-9 looking at each image for 20 ms instead of 30 (a third less simulation) | **41.9%** ± 1.0 | 42.8% / 40.2% / 42.2% / 42.0% / 42.4% | 1.642 | 97,538 | 97,578 | 0.108 | 0.43 | 430 |
| s9-w25 | SPARC-dev-9 looking at each image for 25 ms instead of 30 | **41.5%** ± 1.1 | 42.3% / 40.5% / 41.6% / 40.4% / 42.9% | 1.660 | 97,537 | 98,178 | 0.109 | 0.43 | 423 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s9-w20 | 33.4% | 36.2% | 38.4% | 39.3% | 40.6% | 41.6% | 42.1% | 42.0% | 41.9% |
| s9-w25 | 32.4% | 35.4% | 37.6% | 39.2% | 40.0% | 40.4% | 41.4% | 41.5% | 41.5% |
