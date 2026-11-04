# Benchmark: fixed-fashion vs basic networks (2026-11-03 23:27)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-fixed | f9-local with layer 1 -> 2 weights not learned: moving neurons is the only way that wiring changes | **86.8%** ± 0.4 | 86.9% / 86.8% / 87.2% / 87.0% / 86.2% | 0.361 | 65,617 | 67,684 | 0.180 | 1.32 | 1,283 |
| f9-fixed-static | the same, every neuron frozen: layer 1 -> 2 wiring can't change at all | **86.5%** ± 0.5 | 86.4% / 86.8% / 86.9% / 86.7% / 85.7% | 0.367 | 65,361 | 66,630 | 0.170 | 1.32 | 1,298 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-fixed | 80.3% | 83.6% | 84.8% | 85.5% | 86.2% | 86.7% | 86.6% | 86.7% | 86.8% |
| f9-fixed-static | 78.6% | 83.6% | 84.9% | 85.9% | 86.1% | 86.5% | 86.4% | 86.6% | 86.5% |
