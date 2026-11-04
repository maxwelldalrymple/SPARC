# Benchmark: lws36-mnist vs basic networks (2026-11-03 23:06)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s11-lw-static | 36 frozen fields with each neuron learning its own field width (no movement) | **95.7%** ± 0.2 | 95.5% / 95.5% / 96.0% / 95.7% / 95.9% | 0.151 | 29,197 | 29,364 | 0.069 | 3.28 | 3,259 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s11-lw-static | 92.3% | 94.2% | 94.7% | 94.9% | 95.5% | 95.6% | 95.5% | 95.7% | 95.7% |
