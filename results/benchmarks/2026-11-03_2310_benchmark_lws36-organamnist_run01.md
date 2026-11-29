# Benchmark: lws36-organamnist vs basic networks (2026-11-03 23:10)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s11-lw-static | 36 frozen fields with each neuron learning its own field width (no movement) | **84.8%** ± 0.6 | 83.7% / 85.3% / 85.0% / 84.7% / 85.2% | 0.462 | 29,220 | 29,308 | 0.048 | 2.90 | 2,892 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s11-lw-static | 72.4% | 77.8% | 80.6% | 82.0% | 83.2% | 84.0% | 84.3% | 84.7% | 84.8% |
