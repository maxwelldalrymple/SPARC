# Benchmark: lws81-organamnist vs basic networks (2026-11-03 23:10)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-lw-static | 81 frozen fields with each neuron learning its own field width (no movement) | **90.3%** ± 1.2 | 90.8% / 89.2% / 91.6% / 90.9% / 88.8% | 0.305 | 65,377 | 65,464 | 0.079 | 1.38 | 1,379 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-lw-static | 76.3% | 82.5% | 86.0% | 87.7% | 88.7% | 89.4% | 89.8% | 90.2% | 90.3% |
