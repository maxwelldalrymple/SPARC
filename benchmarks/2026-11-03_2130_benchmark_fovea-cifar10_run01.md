# Benchmark: fovea-cifar10 vs basic networks (2026-11-03 21:30)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| fov-dense | Fovea reference: SPARC-dev-9 with a 6x6 first layer that sees every pixel | **36.6%** ± 0.9 | 37.5% / 36.8% / 35.2% / 36.8% / 37.0% | 1.786 | 29,212 | 29,500 | 0.157 | 1.25 | 1,242 |
| fov-move | Fovea test: 36 first-layer receptive fields (6x6) that move (push 64, held on the image) | **32.9%** ± 1.1 | 34.4% / 31.9% / 33.6% / 32.5% / 32.1% | 1.832 | 29,242 | 29,074 | 0.157 | 1.12 | 1,131 |
| fov-static | Fovea test: the same 36 fields frozen in an even grid, no rewiring | **31.9%** ± 0.8 | 32.6% / 31.9% / 30.6% / 32.7% / 31.9% | 1.853 | 29,197 | 28,923 | 0.156 | 1.09 | 1,104 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| fov-dense | 30.1% | 32.1% | 33.5% | 34.2% | 34.6% | 35.9% | 36.1% | 37.0% | 36.6% |
| fov-move | 26.2% | 29.5% | 31.0% | 31.6% | 32.3% | 32.0% | 32.3% | 32.8% | 32.9% |
| fov-static | 26.1% | 29.1% | 30.0% | 30.1% | 31.3% | 31.5% | 31.7% | 31.8% | 31.9% |
