# Benchmark: fixed-cifar10 vs basic networks (2026-11-03 23:31)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-fixed | f9-local with layer 1 -> 2 weights not learned: moving neurons is the only way that wiring changes | **37.7%** ± 0.6 | 37.4% / 38.0% / 37.6% / 38.6% / 36.9% | 1.740 | 65,603 | 66,210 | 0.154 | 0.57 | 569 |
| f9-fixed-static | the same, every neuron frozen: layer 1 -> 2 wiring can't change at all | **34.5%** ± 1.2 | 34.8% / 32.6% / 35.7% / 35.4% / 34.2% | 1.789 | 65,361 | 65,462 | 0.155 | 0.53 | 528 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-fixed | 26.4% | 30.9% | 33.1% | 35.5% | 35.4% | 36.4% | 37.2% | 37.3% | 37.7% |
| f9-fixed-static | 25.8% | 30.0% | 31.8% | 33.7% | 34.2% | 34.4% | 34.5% | 34.6% | 34.5% |
