# Benchmark: dev11-mnist vs basic networks (2026-11-03 20:29)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s9-static | SPARC-dev-9 neurons and wiring, frozen in place, no rewiring (what movement and rewiring add) | **96.9%** ± 0.3 | 96.8% / 97.0% / 97.2% / 96.5% / 97.1% | 0.117 | 97,492 | 98,571 | 0.337 | 0.99 | 983 |
| sparc-11 | SPARC-dev-11: SPARC-dev-9 with receptive fields (each first-layer neuron sees only the pixels near it) | **96.6%** ± 0.4 | 96.0% / 97.1% / 96.7% / 96.5% / 96.8% | 0.116 | 97,532 | 97,027 | 0.368 | 0.99 | 996 |
| s11-static | SPARC-dev-11 frozen in place, no rewiring: receptive fields stay where they start | **96.5%** ± 0.4 | 96.3% / 96.7% / 96.0% / 96.4% / 97.0% | 0.113 | 97,492 | 96,738 | 0.357 | 0.99 | 997 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s9-static | 94.4% | 95.6% | 95.8% | 96.4% | 96.7% | 96.8% | 96.9% | 96.9% | 96.9% |
| sparc-11 | 93.3% | 95.1% | 95.7% | 95.9% | 96.2% | 96.5% | 96.4% | 96.6% | 96.6% |
| s11-static | 93.6% | 95.2% | 95.7% | 96.0% | 96.2% | 96.4% | 96.5% | 96.5% | 96.5% |
