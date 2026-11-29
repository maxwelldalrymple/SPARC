# Benchmark: local-mnist vs basic networks (2026-11-03 23:16)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-local-static | the same with every neuron frozen in place (local wiring fixed by the starting grid) | **96.6%** ± 0.5 | 97.0% / 96.7% / 97.0% / 96.4% / 95.9% | 0.116 | 65,361 | 65,798 | 0.157 | 1.48 | 1,468 |
| f9-local | 81 moving fields with learned widths, second layer hearing only nearby first-layer neurons (8 px) | **96.5%** ± 0.1 | 96.5% / 96.5% / 96.5% / 96.5% / 96.4% | 0.115 | 65,648 | 66,643 | 0.177 | 1.47 | 1,448 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-local-static | 93.4% | 95.2% | 95.9% | 96.1% | 96.5% | 96.4% | 96.5% | 96.6% | 96.6% |
| f9-local | 93.8% | 95.0% | 95.7% | 96.2% | 96.4% | 96.5% | 96.5% | 96.5% | 96.5% |
