# Benchmark: combo-organamnist vs basic networks (2026-11-03 22:04)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| fov-combo | dev-11 candidate: 36 moving fields 5 pixels wide that bounce off the image's edge | **81.6%** ± 1.1 | 80.2% / 83.0% / 82.1% / 81.3% / 81.2% | 0.540 | 29,270 | 29,281 | 0.061 | 2.79 | 2,785 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| fov-combo | 71.2% | 76.2% | 78.0% | 79.2% | 80.4% | 80.9% | 81.5% | 81.5% | 81.6% |
