# Benchmark: tiling-organamnist vs basic networks (2026-11-03 21:16)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s11-retina | SPARC-dev-11, push 64, fields held on the image (can't leave the eye) | **88.0%** ± 0.7 | 87.2% / 87.5% / 88.6% / 88.0% / 88.8% | 0.364 | 97,860 | 97,727 | 0.224 | 0.90 | 901 |
| s11-tiling | SPARC-dev-11, push 64, fields held on the image and keeping their spacing (tiling 0.1) | **86.0%** ± 0.7 | 86.5% / 87.1% / 85.2% / 85.8% / 85.7% | 0.420 | 97,886 | 97,517 | 0.233 | 0.88 | 882 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s11-retina | 75.4% | 80.7% | 83.3% | 85.2% | 86.2% | 87.2% | 87.7% | 88.0% | 88.0% |
| s11-tiling | 74.4% | 79.5% | 81.5% | 83.5% | 84.7% | 85.5% | 85.8% | 85.9% | 86.0% |
