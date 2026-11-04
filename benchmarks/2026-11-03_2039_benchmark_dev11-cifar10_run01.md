# Benchmark: dev11-cifar10 vs basic networks (2026-11-03 20:39)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s9-static | SPARC-dev-9 neurons and wiring, frozen in place, no rewiring (what movement and rewiring add) | **41.6%** ± 0.7 | 42.7% / 40.8% / 41.3% / 41.4% / 42.0% | 1.653 | 97,492 | 98,510 | 0.301 | 0.43 | 423 |
| s11-static | SPARC-dev-11 frozen in place, no rewiring: receptive fields stay where they start | **41.5%** ± 1.3 | 39.5% / 42.4% / 41.2% / 43.0% / 41.2% | 1.635 | 97,492 | 96,362 | 0.287 | 0.43 | 430 |
| sparc-11 | SPARC-dev-11: SPARC-dev-9 with receptive fields (each first-layer neuron sees only the pixels near it) | **41.2%** ± 0.6 | 41.5% / 42.0% / 40.5% / 40.9% / 41.1% | 1.642 | 97,507 | 96,335 | 0.294 | 0.42 | 428 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s9-static | 33.1% | 35.4% | 37.4% | 39.0% | 39.6% | 40.7% | 41.6% | 41.5% | 41.6% |
| s11-static | 31.6% | 36.2% | 37.8% | 39.4% | 39.6% | 40.7% | 41.2% | 41.4% | 41.5% |
| sparc-11 | 31.6% | 35.6% | 37.7% | 39.6% | 40.3% | 40.9% | 40.9% | 41.3% | 41.2% |
