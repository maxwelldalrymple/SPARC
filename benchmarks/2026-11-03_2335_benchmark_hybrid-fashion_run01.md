# Benchmark: hybrid-fashion vs basic networks (2026-11-03 23:35)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-hybrid-static | the same hybrid with every neuron frozen | **87.7%** ± 0.2 | 87.6% / 87.5% / 88.0% / 87.7% / 87.5% | 0.343 | 65,361 | 66,410 | 0.169 | 1.34 | 1,320 |
| f9-hybrid | f9-local with layer 1 -> 2 weights learning at a tenth of the normal rate (movement leads) | **87.4%** ± 0.8 | 87.5% / 87.0% / 88.6% / 87.6% / 86.4% | 0.352 | 65,622 | 67,377 | 0.169 | 1.33 | 1,297 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-hybrid-static | 81.3% | 85.0% | 86.1% | 86.7% | 87.2% | 87.7% | 87.8% | 87.7% | 87.7% |
| f9-hybrid | 82.3% | 84.8% | 85.9% | 86.4% | 86.9% | 87.2% | 87.3% | 87.4% | 87.4% |
