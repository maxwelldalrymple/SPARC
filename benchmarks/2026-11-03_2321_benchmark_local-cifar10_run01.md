# Benchmark: local-cifar10 vs basic networks (2026-11-03 23:21)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-local-static | the same with every neuron frozen in place (local wiring fixed by the starting grid) | **40.8%** ± 1.0 | 40.4% / 42.4% / 40.5% / 39.9% / 40.8% | 1.669 | 65,361 | 65,167 | 0.164 | 0.62 | 626 |
| f9-local | 81 moving fields with learned widths, second layer hearing only nearby first-layer neurons (8 px) | **39.9%** ± 0.6 | 39.4% / 40.1% / 40.0% / 40.8% / 39.3% | 1.674 | 65,592 | 65,743 | 0.159 | 0.61 | 607 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-local-static | 30.3% | 34.9% | 37.5% | 38.3% | 39.3% | 39.5% | 40.3% | 40.7% | 40.8% |
| f9-local | 29.6% | 34.2% | 36.5% | 37.4% | 38.6% | 39.1% | 39.8% | 40.0% | 39.9% |
