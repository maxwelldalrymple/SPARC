# Benchmark: hybrid-cifar10 vs basic networks (2026-11-03 23:40)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-hybrid-static | the same hybrid with every neuron frozen | **38.8%** ± 0.9 | 37.8% / 39.8% / 39.2% / 39.6% / 37.9% | 1.707 | 65,361 | 65,474 | 0.166 | 0.59 | 593 |
| f9-hybrid | f9-local with layer 1 -> 2 weights learning at a tenth of the normal rate (movement leads) | **38.7%** ± 0.8 | 38.4% / 39.0% / 40.0% / 38.4% / 37.8% | 1.703 | 65,596 | 66,044 | 0.190 | 0.59 | 586 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-hybrid-static | 28.5% | 34.3% | 35.5% | 37.0% | 37.7% | 38.4% | 38.5% | 38.4% | 38.8% |
| f9-hybrid | 28.6% | 33.4% | 34.9% | 36.2% | 37.2% | 38.0% | 38.6% | 38.4% | 38.7% |
