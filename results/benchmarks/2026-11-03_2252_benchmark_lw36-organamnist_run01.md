# Benchmark: lw36-organamnist vs basic networks (2026-11-03 22:52)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s11-lw | SPARC-dev-11 with each neuron learning its own field width (from 5 pixels) | **85.7%** ± 0.7 | 84.5% / 86.4% / 85.8% / 86.2% / 85.9% | 0.441 | 29,274 | 29,479 | 0.061 | 2.93 | 2,909 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s11-lw | 71.8% | 77.5% | 80.1% | 82.4% | 83.8% | 84.4% | 85.1% | 85.4% | 85.7% |
