# Benchmark: fovea-fashion vs basic networks (2026-11-03 21:25)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| fov-dense | Fovea reference: SPARC-dev-9 with a 6x6 first layer that sees every pixel | **87.8%** ± 0.5 | 87.1% / 87.6% / 87.5% / 88.3% / 88.2% | 0.349 | 29,214 | 29,924 | 0.166 | 3.00 | 2,932 |
| fov-move | Fovea test: 36 first-layer receptive fields (6x6) that move (push 64, held on the image) | **85.3%** ± 0.5 | 85.0% / 85.5% / 85.8% / 85.7% / 84.6% | 0.406 | 29,247 | 29,390 | 0.171 | 2.92 | 2,903 |
| fov-static | Fovea test: the same 36 fields frozen in an even grid, no rewiring | **84.9%** ± 0.7 | 83.9% / 85.5% / 85.5% / 85.0% / 84.5% | 0.413 | 29,197 | 29,180 | 0.153 | 2.91 | 2,908 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| fov-dense | 83.5% | 85.7% | 86.2% | 87.2% | 87.3% | 87.3% | 87.6% | 87.7% | 87.8% |
| fov-move | 79.6% | 82.3% | 83.6% | 83.9% | 84.4% | 84.7% | 85.0% | 85.0% | 85.3% |
| fov-static | 79.0% | 82.5% | 83.4% | 83.7% | 84.0% | 84.7% | 84.9% | 84.8% | 84.9% |
