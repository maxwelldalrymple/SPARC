# Benchmark: fixed-organamnist vs basic networks (2026-11-03 23:29)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-fixed | f9-local with layer 1 -> 2 weights not learned: moving neurons is the only way that wiring changes | **84.7%** ± 1.6 | 85.2% / 82.9% / 87.1% / 84.2% / 84.0% | 0.472 | 65,608 | 67,060 | 0.160 | 1.29 | 1,262 |
| f9-fixed-static | the same, every neuron frozen: layer 1 -> 2 wiring can't change at all | **83.5%** ± 2.3 | 84.5% / 80.3% / 86.3% / 84.2% / 82.4% | 0.500 | 65,377 | 66,271 | 0.150 | 1.28 | 1,261 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-fixed | 64.9% | 75.4% | 79.2% | 81.5% | 83.0% | 83.8% | 84.4% | 84.6% | 84.7% |
| f9-fixed-static | 62.3% | 73.3% | 77.6% | 79.8% | 81.8% | 82.9% | 83.4% | 83.5% | 83.5% |
