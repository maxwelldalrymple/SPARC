# Benchmark: bounce-organamnist vs basic networks (2026-11-03 21:57)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| fov-move-bounce | Fovea test, 36 moving fields that bounce off the image's edge instead of stopping there | **78.4%** ± 1.0 | 76.9% / 78.9% / 79.4% / 79.1% / 77.8% | 0.634 | 29,273 | 29,315 | 0.063 | 2.68 | 2,675 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| fov-move-bounce | 66.8% | 72.6% | 74.3% | 76.8% | 77.3% | 77.6% | 78.1% | 78.4% | 78.4% |
