# Benchmark: hybrid-organamnist vs basic networks (2026-11-03 23:38)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-hybrid | f9-local with layer 1 -> 2 weights learning at a tenth of the normal rate (movement leads) | **87.8%** ± 1.7 | 88.7% / 84.9% / 89.2% / 87.9% / 88.3% | 0.371 | 65,599 | 66,822 | 0.184 | 1.34 | 1,314 |
| f9-hybrid-static | the same hybrid with every neuron frozen | **87.2%** ± 1.2 | 87.2% / 85.8% / 88.7% / 88.0% / 86.2% | 0.391 | 65,377 | 66,154 | 0.168 | 1.33 | 1,318 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-hybrid | 71.0% | 78.8% | 82.7% | 84.2% | 86.0% | 86.8% | 87.5% | 87.8% | 87.8% |
| f9-hybrid-static | 69.8% | 78.0% | 81.8% | 83.8% | 85.4% | 86.5% | 87.2% | 87.3% | 87.2% |
