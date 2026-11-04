# Benchmark: fixed-mnist vs basic networks (2026-11-03 23:25)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-fixed | f9-local with layer 1 -> 2 weights not learned: moving neurons is the only way that wiring changes | **95.6%** ± 0.4 | 95.5% / 95.0% / 96.2% / 95.9% / 95.5% | 0.154 | 65,651 | 67,087 | 0.204 | 1.46 | 1,425 |
| f9-fixed-static | the same, every neuron frozen: layer 1 -> 2 wiring can't change at all | **95.1%** ± 0.4 | 95.5% / 94.8% / 95.5% / 95.0% / 94.8% | 0.171 | 65,361 | 66,331 | 0.195 | 1.45 | 1,434 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-fixed | 91.5% | 93.9% | 94.8% | 95.1% | 95.5% | 95.5% | 95.6% | 95.6% | 95.6% |
| f9-fixed-static | 90.0% | 93.3% | 94.0% | 94.6% | 94.8% | 95.1% | 95.1% | 95.1% | 95.1% |
