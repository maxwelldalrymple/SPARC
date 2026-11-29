# Benchmark: fixed-kmnist vs basic networks (2026-11-03 23:28)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-fixed | f9-local with layer 1 -> 2 weights not learned: moving neurons is the only way that wiring changes | **91.7%** ± 0.6 | 91.5% / 91.2% / 92.3% / 91.1% / 92.3% | 0.289 | 65,631 | 67,415 | 0.171 | 1.40 | 1,360 |
| f9-fixed-static | the same, every neuron frozen: layer 1 -> 2 wiring can't change at all | **91.2%** ± 0.8 | 90.8% / 92.5% / 91.6% / 90.5% / 90.6% | 0.310 | 65,361 | 66,659 | 0.156 | 1.40 | 1,369 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-fixed | 83.6% | 88.8% | 89.9% | 90.6% | 91.0% | 91.4% | 91.4% | 91.7% | 91.7% |
| f9-fixed-static | 82.3% | 87.3% | 89.3% | 90.1% | 90.6% | 91.1% | 91.0% | 91.1% | 91.2% |
