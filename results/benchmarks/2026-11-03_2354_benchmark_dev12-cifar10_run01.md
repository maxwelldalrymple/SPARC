# Benchmark: dev12-cifar10 vs basic networks (2026-11-03 23:54)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s12-cand | dev-12 candidate: f9-fixed with fixed input weights too - only the readout, biases and thresholds learn by weight; movement, field size and rewiring do the rest | **26.0%** ± 0.5 | 25.9% / 26.8% / 25.6% / 25.4% / 26.2% | 2.033 | 65,604 | 66,303 | 0.210 | 0.40 | 392 |
| s12-cand-static | the dev-12 candidate frozen in place | **21.6%** ± 1.1 | 23.2% / 22.1% / 20.6% / 21.0% / 21.1% | 2.107 | 65,361 | 64,612 | 0.185 | 0.33 | 334 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s12-cand | 20.9% | 23.4% | 24.0% | 24.8% | 25.1% | 25.0% | 25.7% | 26.0% | 26.0% |
| s12-cand-static | 18.2% | 20.6% | 20.8% | 21.8% | 21.9% | 21.8% | 21.9% | 21.6% | 21.6% |
