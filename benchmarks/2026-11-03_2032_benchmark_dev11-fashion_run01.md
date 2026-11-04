# Benchmark: dev11-fashion vs basic networks (2026-11-03 20:32)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s9-static | SPARC-dev-9 neurons and wiring, frozen in place, no rewiring (what movement and rewiring add) | **88.3%** ± 0.4 | 88.4% / 87.7% / 88.4% / 88.3% / 88.8% | 0.325 | 97,492 | 99,417 | 0.351 | 0.91 | 888 |
| s11-static | SPARC-dev-11 frozen in place, no rewiring: receptive fields stay where they start | **87.6%** ± 0.5 | 86.8% / 87.9% / 87.6% / 87.9% / 87.6% | 0.338 | 97,492 | 96,809 | 0.334 | 0.90 | 905 |
| sparc-11 | SPARC-dev-11: SPARC-dev-9 with receptive fields (each first-layer neuron sees only the pixels near it) | **87.6%** ± 0.6 | 87.5% / 88.3% / 87.4% / 88.0% / 86.7% | 0.336 | 97,532 | 96,988 | 0.347 | 0.90 | 903 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s9-static | 84.5% | 86.1% | 86.6% | 87.5% | 87.7% | 88.3% | 88.4% | 88.3% | 88.3% |
| s11-static | 82.5% | 85.2% | 86.0% | 86.6% | 87.1% | 87.0% | 87.3% | 87.4% | 87.6% |
| sparc-11 | 82.4% | 85.1% | 86.2% | 86.7% | 86.8% | 87.1% | 87.4% | 87.4% | 87.6% |
