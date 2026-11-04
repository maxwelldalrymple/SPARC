# Benchmark: fovea-mnist vs basic networks (2026-11-03 21:24)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| fov-dense | Fovea reference: SPARC-dev-9 with a 6x6 first layer that sees every pixel | **95.3%** ± 0.4 | 94.8% / 95.4% / 95.8% / 95.5% / 95.0% | 0.168 | 29,197 | 29,621 | 0.163 | 3.26 | 3,217 |
| fov-move | Fovea test: 36 first-layer receptive fields (6x6) that move (push 64, held on the image) | **94.8%** ± 0.4 | 94.5% / 94.7% / 95.5% / 94.7% / 95.0% | 0.177 | 29,252 | 29,370 | 0.174 | 3.24 | 3,229 |
| fov-static | Fovea test: the same 36 fields frozen in an even grid, no rewiring | **93.5%** ± 0.5 | 93.0% / 93.2% / 94.4% / 93.2% / 93.7% | 0.225 | 29,197 | 29,219 | 0.176 | 3.20 | 3,200 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| fov-dense | 92.5% | 93.9% | 94.4% | 95.0% | 95.0% | 95.1% | 95.3% | 95.3% | 95.3% |
| fov-move | 90.6% | 92.4% | 93.7% | 94.0% | 94.4% | 94.6% | 94.7% | 94.9% | 94.8% |
| fov-static | 87.8% | 91.3% | 92.1% | 92.8% | 93.0% | 93.2% | 93.3% | 93.6% | 93.5% |
