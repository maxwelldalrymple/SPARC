# Benchmark: hybrid-mnist vs basic networks (2026-11-03 23:34)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-hybrid | f9-local with layer 1 -> 2 weights learning at a tenth of the normal rate (movement leads) | **96.2%** ± 0.5 | 95.8% / 95.7% / 96.9% / 96.4% / 96.5% | 0.126 | 65,661 | 66,925 | 0.166 | 1.47 | 1,438 |
| f9-hybrid-static | the same hybrid with every neuron frozen | **96.0%** ± 0.2 | 96.2% / 96.1% / 96.2% / 96.0% / 95.6% | 0.137 | 65,361 | 66,219 | 0.170 | 1.47 | 1,450 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-hybrid | 92.8% | 94.6% | 95.2% | 95.6% | 95.9% | 96.2% | 96.1% | 96.2% | 96.2% |
| f9-hybrid-static | 92.2% | 94.5% | 95.1% | 95.4% | 95.7% | 95.9% | 96.0% | 95.9% | 96.0% |
