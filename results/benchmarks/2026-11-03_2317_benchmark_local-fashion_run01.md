# Benchmark: local-fashion vs basic networks (2026-11-03 23:17)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-local-static | the same with every neuron frozen in place (local wiring fixed by the starting grid) | **87.8%** ± 0.5 | 88.1% / 87.7% / 88.4% / 87.8% / 87.2% | 0.341 | 65,361 | 65,987 | 0.159 | 1.34 | 1,331 |
| f9-local | 81 moving fields with learned widths, second layer hearing only nearby first-layer neurons (8 px) | **87.7%** ± 0.4 | 87.7% / 87.5% / 88.3% / 87.6% / 87.2% | 0.342 | 65,608 | 66,957 | 0.168 | 1.34 | 1,309 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-local-static | 82.6% | 85.2% | 86.2% | 86.9% | 87.1% | 87.5% | 87.8% | 87.8% | 87.8% |
| f9-local | 82.4% | 85.0% | 85.9% | 86.4% | 86.8% | 87.3% | 87.5% | 87.7% | 87.7% |
