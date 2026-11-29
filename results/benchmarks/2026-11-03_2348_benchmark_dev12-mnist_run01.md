# Benchmark: dev12-mnist vs basic networks (2026-11-03 23:48)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s12-cand | dev-12 candidate: f9-fixed with fixed input weights too - only the readout, biases and thresholds learn by weight; movement, field size and rewiring do the rest | **73.9%** ± 3.1 | 76.2% / 71.0% / 78.1% / 72.5% / 71.7% | 0.818 | 65,649 | 66,954 | 0.244 | 1.13 | 1,104 |
| s12-cand-static | the dev-12 candidate frozen in place | **59.5%** ± 3.7 | 61.7% / 57.0% / 63.0% / 61.7% / 54.2% | 1.241 | 65,361 | 64,896 | 0.195 | 0.91 | 917 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s12-cand | 55.5% | 65.9% | 69.3% | 71.1% | 72.0% | 73.5% | 73.4% | 73.7% | 73.9% |
| s12-cand-static | 41.0% | 52.7% | 55.3% | 56.7% | 57.6% | 58.8% | 59.0% | 59.4% | 59.5% |
