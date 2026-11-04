# Benchmark: tiling-cifar10 vs basic networks (2026-11-03 21:17)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s11-retina | SPARC-dev-11, push 64, fields held on the image (can't leave the eye) | **40.6%** ± 0.9 | 40.1% / 42.0% / 39.9% / 40.6% / 40.5% | 1.651 | 97,860 | 97,110 | 0.207 | 0.42 | 418 |
| s11-tiling | SPARC-dev-11, push 64, fields held on the image and keeping their spacing (tiling 0.1) | **38.9%** ± 1.0 | 39.2% / 38.7% / 38.9% / 40.3% / 37.6% | 1.691 | 97,879 | 97,041 | 0.223 | 0.40 | 401 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s11-retina | 31.1% | 34.9% | 36.6% | 38.4% | 38.8% | 39.9% | 40.3% | 40.0% | 40.6% |
| s11-tiling | 30.9% | 34.7% | 35.1% | 36.8% | 38.0% | 38.4% | 38.9% | 38.5% | 38.9% |
