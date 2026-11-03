# Benchmark: SPARC-6 speed organamnist vs basic networks (2026-11-03 03:06)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **89.9%** ± 0.4 | 90.0% / 89.2% / 90.2% / 90.0% / 90.0% | 0.314 | 99,784 | 99,616 | 0.011 | 0.90 | 902 |
| sparc-6 | SPARC-6: SPARC-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **88.7%** ± 0.8 | 88.4% / 88.3% / 88.0% / 88.7% / 90.0% | 0.358 | 96,288 | 99,317 | 0.410 | 0.92 | 893 |
| s6-w30 | SPARC-6 looking at each image for 30 ms instead of 60 (half the simulated time: faster) | **88.5%** ± 1.1 | 88.7% / 88.6% / 88.5% / 86.8% / 90.0% | 0.368 | 96,291 | 97,336 | 0.260 | 0.92 | 909 |
| s6-fast | SPARC-6 with both: 128 images per step and 30 ms per image | **88.1%** ± 1.1 | 88.8% / 87.9% / 88.1% / 86.4% / 89.2% | 0.392 | 96,292 | 97,162 | 0.166 | 0.91 | 907 |
| s6-b128 | SPARC-6 learning from 128 images per step instead of 64 (fewer, bigger steps: faster) | **87.9%** ± 1.6 | 89.8% / 87.4% / 87.5% / 85.8% / 89.1% | 0.385 | 96,289 | 98,826 | 0.292 | 0.91 | 889 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 80.3% | 86.8% | 89.9% |
| sparc-6 | 81.1% | 86.2% | 88.7% |
| s6-w30 | 80.9% | 86.2% | 88.5% |
| s6-fast | 77.4% | 84.7% | 88.1% |
| s6-b128 | 78.2% | 85.5% | 87.9% |
