# Benchmark: local-organamnist vs basic networks (2026-11-03 23:20)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-local-static | the same with every neuron frozen in place (local wiring fixed by the starting grid) | **89.9%** ± 0.8 | 90.6% / 89.1% / 90.8% / 90.0% / 88.9% | 0.333 | 65,377 | 65,761 | 0.159 | 1.37 | 1,367 |
| f9-local | 81 moving fields with learned widths, second layer hearing only nearby first-layer neurons (8 px) | **89.7%** ± 0.9 | 89.8% / 89.5% / 90.6% / 90.3% / 88.3% | 0.328 | 65,590 | 66,561 | 0.161 | 1.37 | 1,347 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-local-static | 74.1% | 81.2% | 84.6% | 86.8% | 88.0% | 89.0% | 89.7% | 89.8% | 89.9% |
| f9-local | 74.2% | 81.3% | 84.9% | 86.7% | 88.2% | 88.8% | 89.5% | 89.6% | 89.7% |
