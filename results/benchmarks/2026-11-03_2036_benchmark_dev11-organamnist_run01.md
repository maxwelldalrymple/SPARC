# Benchmark: dev11-organamnist vs basic networks (2026-11-03 20:36)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s9-static | SPARC-dev-9 neurons and wiring, frozen in place, no rewiring (what movement and rewiring add) | **94.5%** ± 0.7 | 94.6% / 94.0% / 95.0% / 93.7% / 95.3% | 0.189 | 97,509 | 99,015 | 0.296 | 0.97 | 955 |
| s11-static | SPARC-dev-11 frozen in place, no rewiring: receptive fields stay where they start | **87.7%** ± 0.7 | 87.0% / 88.1% / 87.4% / 88.8% / 87.5% | 0.367 | 97,509 | 96,764 | 0.297 | 0.90 | 907 |
| sparc-11 | SPARC-dev-11: SPARC-dev-9 with receptive fields (each first-layer neuron sees only the pixels near it) | **86.8%** ± 0.8 | 87.6% / 87.2% / 85.5% / 87.0% / 86.7% | 0.388 | 97,536 | 96,874 | 0.316 | 0.89 | 896 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s9-static | 81.7% | 87.8% | 90.2% | 91.9% | 93.4% | 94.1% | 94.3% | 94.5% | 94.5% |
| s11-static | 75.0% | 80.7% | 83.7% | 85.2% | 86.4% | 87.0% | 87.2% | 87.7% | 87.7% |
| sparc-11 | 74.9% | 80.5% | 83.1% | 84.2% | 85.9% | 86.0% | 86.7% | 87.0% | 86.8% |
