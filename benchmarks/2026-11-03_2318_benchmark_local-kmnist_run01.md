# Benchmark: local-kmnist vs basic networks (2026-11-03 23:18)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-local-static | the same with every neuron frozen in place (local wiring fixed by the starting grid) | **93.0%** ± 0.4 | 92.8% / 93.5% / 93.4% / 93.0% / 92.5% | 0.242 | 65,361 | 66,065 | 0.146 | 1.42 | 1,408 |
| f9-local | 81 moving fields with learned widths, second layer hearing only nearby first-layer neurons (8 px) | **93.0%** ± 0.3 | 93.0% / 92.9% / 93.4% / 93.2% / 92.5% | 0.243 | 65,623 | 66,845 | 0.151 | 1.42 | 1,392 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-local-static | 87.0% | 90.5% | 91.7% | 92.2% | 92.6% | 92.9% | 92.8% | 92.8% | 93.0% |
| f9-local | 87.0% | 90.5% | 91.6% | 92.0% | 92.5% | 92.7% | 93.0% | 93.1% | 93.0% |
