# Benchmark: tiling-mnist vs basic networks (2026-11-03 21:11)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s11-retina | SPARC-dev-11, push 64, fields held on the image (can't leave the eye) | **96.7%** ± 0.3 | 96.4% / 97.0% / 96.9% / 96.3% / 96.9% | 0.107 | 97,847 | 97,821 | 0.247 | 0.99 | 988 |
| s11-tiling | SPARC-dev-11, push 64, fields held on the image and keeping their spacing (tiling 0.1) | **95.9%** ± 0.3 | 95.5% / 96.5% / 95.9% / 95.9% / 96.0% | 0.136 | 97,868 | 97,688 | 0.220 | 0.98 | 982 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s11-retina | 93.4% | 95.2% | 96.1% | 96.2% | 96.5% | 96.6% | 96.8% | 96.7% | 96.7% |
| s11-tiling | 92.9% | 94.2% | 94.8% | 95.7% | 95.7% | 96.0% | 96.1% | 95.8% | 95.9% |
