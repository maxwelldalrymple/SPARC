# Benchmark: tiling-fashion vs basic networks (2026-11-03 21:12)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s11-retina | SPARC-dev-11, push 64, fields held on the image (can't leave the eye) | **87.6%** ± 0.3 | 87.5% / 87.6% / 87.4% / 87.3% / 88.1% | 0.336 | 97,856 | 97,882 | 0.213 | 0.89 | 895 |
| s11-tiling | SPARC-dev-11, push 64, fields held on the image and keeping their spacing (tiling 0.1) | **86.4%** ± 0.5 | 86.2% / 85.9% / 87.2% / 86.6% / 86.0% | 0.358 | 97,889 | 97,789 | 0.224 | 0.88 | 883 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s11-retina | 81.9% | 84.5% | 85.9% | 86.2% | 87.1% | 87.2% | 87.5% | 87.6% | 87.6% |
| s11-tiling | 82.5% | 84.3% | 85.5% | 86.0% | 86.4% | 86.8% | 86.9% | 86.8% | 86.4% |
