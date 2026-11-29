# Benchmark: lws36-kmnist vs basic networks (2026-11-03 23:09)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s11-lw-static | 36 frozen fields with each neuron learning its own field width (no movement) | **90.6%** ± 0.7 | 89.6% / 91.0% / 90.3% / 91.6% / 90.6% | 0.325 | 29,197 | 29,533 | 0.057 | 3.10 | 3,068 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s11-lw-static | 85.4% | 88.2% | 89.0% | 89.7% | 90.2% | 90.3% | 90.7% | 90.6% | 90.6% |
