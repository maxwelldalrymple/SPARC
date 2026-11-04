# Benchmark: dev12-organamnist vs basic networks (2026-11-03 23:53)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s12-cand | dev-12 candidate: f9-fixed with fixed input weights too - only the readout, biases and thresholds learn by weight; movement, field size and rewiring do the rest | **54.3%** ± 1.8 | 57.1% / 53.1% / 54.5% / 54.4% / 52.4% | 1.283 | 65,657 | 67,034 | 0.191 | 0.83 | 810 |
| s12-cand-static | the dev-12 candidate frozen in place | **44.4%** ± 4.0 | 49.0% / 40.8% / 48.4% / 42.4% / 41.4% | 1.564 | 65,377 | 64,650 | 0.160 | 0.68 | 687 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s12-cand | 37.8% | 46.6% | 50.3% | 52.3% | 53.0% | 53.7% | 54.2% | 54.1% | 54.3% |
| s12-cand-static | 32.5% | 39.5% | 40.2% | 43.6% | 43.9% | 44.3% | 44.2% | 44.4% | 44.4% |
