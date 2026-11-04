# Benchmark: fovea-organamnist vs basic networks (2026-11-03 21:28)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| fov-dense | Fovea reference: SPARC-dev-9 with a 6x6 first layer that sees every pixel | **87.4%** ± 0.5 | 87.4% / 87.0% / 88.3% / 87.1% / 87.4% | 0.397 | 29,237 | 29,721 | 0.173 | 2.99 | 2,942 |
| fov-static | Fovea test: the same 36 fields frozen in an even grid, no rewiring | **78.2%** ± 1.2 | 76.3% / 78.7% / 79.0% / 77.8% / 79.2% | 0.650 | 29,220 | 29,101 | 0.148 | 2.68 | 2,688 |
| fov-move | Fovea test: 36 first-layer receptive fields (6x6) that move (push 64, held on the image) | **78.0%** ± 1.4 | 75.5% / 78.7% / 79.0% / 78.7% / 78.1% | 0.630 | 29,271 | 29,307 | 0.176 | 2.67 | 2,662 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| fov-dense | 75.9% | 80.8% | 83.3% | 84.5% | 85.9% | 86.8% | 87.4% | 87.2% | 87.4% |
| fov-static | 67.2% | 72.5% | 74.9% | 75.9% | 76.6% | 77.3% | 77.8% | 78.0% | 78.2% |
| fov-move | 67.4% | 73.0% | 74.1% | 76.6% | 76.5% | 77.7% | 77.8% | 77.8% | 78.0% |
