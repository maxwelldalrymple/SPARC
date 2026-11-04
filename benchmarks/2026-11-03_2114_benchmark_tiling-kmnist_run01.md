# Benchmark: tiling-kmnist vs basic networks (2026-11-03 21:14)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s11-retina | SPARC-dev-11, push 64, fields held on the image (can't leave the eye) | **92.5%** ± 0.4 | 92.7% / 92.8% / 92.6% / 91.8% / 92.7% | 0.252 | 97,856 | 97,963 | 0.241 | 0.95 | 944 |
| s11-tiling | SPARC-dev-11, push 64, fields held on the image and keeping their spacing (tiling 0.1) | **91.0%** ± 0.4 | 90.8% / 91.6% / 91.0% / 90.6% / 91.0% | 0.298 | 97,873 | 97,794 | 0.246 | 0.93 | 931 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s11-retina | 86.2% | 89.1% | 90.2% | 91.1% | 91.7% | 92.2% | 92.2% | 92.5% | 92.5% |
| s11-tiling | 85.2% | 87.4% | 88.3% | 89.7% | 90.2% | 90.8% | 90.9% | 91.0% | 91.0% |
