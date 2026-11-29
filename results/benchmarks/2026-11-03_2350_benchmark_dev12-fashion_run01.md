# Benchmark: dev12-fashion vs basic networks (2026-11-03 23:50)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s12-cand | dev-12 candidate: f9-fixed with fixed input weights too - only the readout, biases and thresholds learn by weight; movement, field size and rewiring do the rest | **73.4%** ± 1.5 | 74.0% / 72.6% / 75.9% / 72.5% / 72.2% | 0.731 | 65,628 | 67,476 | 0.219 | 1.12 | 1,088 |
| s12-cand-static | the dev-12 candidate frozen in place | **66.4%** ± 1.9 | 66.5% / 66.2% / 69.3% / 66.0% / 64.1% | 0.932 | 65,361 | 64,947 | 0.184 | 1.02 | 1,023 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s12-cand | 59.0% | 67.7% | 70.5% | 71.6% | 72.4% | 72.8% | 73.4% | 73.0% | 73.4% |
| s12-cand-static | 51.1% | 60.2% | 63.8% | 65.4% | 65.9% | 66.2% | 66.5% | 66.6% | 66.4% |
