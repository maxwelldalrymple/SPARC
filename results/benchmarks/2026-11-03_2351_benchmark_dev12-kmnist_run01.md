# Benchmark: dev12-kmnist vs basic networks (2026-11-03 23:51)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s12-cand | dev-12 candidate: f9-fixed with fixed input weights too - only the readout, biases and thresholds learn by weight; movement, field size and rewiring do the rest | **61.5%** ± 3.7 | 62.3% / 57.6% / 66.3% / 63.5% / 58.0% | 1.156 | 65,645 | 66,732 | 0.212 | 0.94 | 922 |
| s12-cand-static | the dev-12 candidate frozen in place | **46.6%** ± 2.9 | 47.0% / 46.9% / 45.5% / 50.8% / 42.7% | 1.564 | 65,361 | 64,818 | 0.157 | 0.71 | 719 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s12-cand | 45.1% | 54.5% | 58.4% | 59.6% | 60.6% | 60.7% | 61.3% | 61.6% | 61.5% |
| s12-cand-static | 33.1% | 41.4% | 43.1% | 44.5% | 45.2% | 46.1% | 46.3% | 46.4% | 46.6% |
