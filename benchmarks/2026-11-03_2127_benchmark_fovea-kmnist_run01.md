# Benchmark: fovea-kmnist vs basic networks (2026-11-03 21:27)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| fov-dense | Fovea reference: SPARC-dev-9 with a 6x6 first layer that sees every pixel | **90.6%** ± 0.2 | 90.8% / 90.6% / 90.5% / 91.0% / 90.3% | 0.329 | 29,197 | 29,869 | 0.174 | 3.10 | 3,034 |
| fov-move | Fovea test: 36 first-layer receptive fields (6x6) that move (push 64, held on the image) | **87.2%** ± 0.9 | 86.0% / 86.9% / 88.2% / 87.8% / 87.0% | 0.417 | 29,242 | 29,412 | 0.176 | 2.98 | 2,963 |
| fov-static | Fovea test: the same 36 fields frozen in an even grid, no rewiring | **85.5%** ± 0.6 | 85.1% / 85.3% / 85.0% / 85.8% / 86.5% | 0.470 | 29,197 | 29,276 | 0.180 | 2.93 | 2,921 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| fov-dense | 86.6% | 88.4% | 89.4% | 90.3% | 90.5% | 90.5% | 90.7% | 90.7% | 90.6% |
| fov-move | 78.3% | 83.0% | 84.3% | 85.6% | 86.4% | 86.5% | 87.1% | 87.0% | 87.2% |
| fov-static | 77.0% | 81.5% | 83.2% | 84.0% | 84.8% | 85.2% | 85.2% | 85.4% | 85.5% |
