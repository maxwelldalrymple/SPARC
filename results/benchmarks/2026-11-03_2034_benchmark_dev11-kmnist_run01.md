# Benchmark: dev11-kmnist vs basic networks (2026-11-03 20:34)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s9-static | SPARC-dev-9 neurons and wiring, frozen in place, no rewiring (what movement and rewiring add) | **93.8%** ± 0.3 | 93.7% / 93.4% / 94.2% / 93.9% / 93.8% | 0.247 | 97,492 | 99,399 | 0.289 | 0.96 | 944 |
| s11-static | SPARC-dev-11 frozen in place, no rewiring: receptive fields stay where they start | **92.6%** ± 0.5 | 92.9% / 92.0% / 92.2% / 92.6% / 93.2% | 0.254 | 97,492 | 96,849 | 0.305 | 0.95 | 956 |
| sparc-11 | SPARC-dev-11: SPARC-dev-9 with receptive fields (each first-layer neuron sees only the pixels near it) | **92.1%** ± 0.6 | 91.9% / 92.6% / 91.5% / 91.7% / 92.8% | 0.261 | 97,514 | 96,997 | 0.332 | 0.94 | 950 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s9-static | 89.8% | 91.6% | 92.6% | 93.0% | 93.5% | 93.7% | 93.8% | 93.8% | 93.8% |
| s11-static | 86.9% | 89.8% | 90.8% | 91.6% | 92.0% | 92.4% | 92.3% | 92.5% | 92.6% |
| sparc-11 | 86.6% | 89.5% | 90.5% | 91.5% | 91.9% | 92.1% | 92.0% | 92.2% | 92.1% |
