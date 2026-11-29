# Benchmark: SPARC-6 speed fashion vs basic networks (2026-11-03 02:37)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **87.4%** ± 0.2 | 87.4% / 87.5% / 87.2% / 87.2% / 87.8% | 0.339 | 99,747 | 99,580 | 0.012 | 0.88 | 878 |
| s6-fast | SPARC-6 with both: 128 images per step and 30 ms per image | **86.9%** ± 0.7 | 87.1% / 87.1% / 87.1% / 85.7% / 87.5% | 0.367 | 96,277 | 97,575 | 0.167 | 0.90 | 890 |
| s6-w30 | SPARC-6 looking at each image for 30 ms instead of 60 (half the simulated time: faster) | **86.9%** ± 0.7 | 86.5% / 86.9% / 86.4% / 86.5% / 88.0% | 0.363 | 96,282 | 97,796 | 0.273 | 0.90 | 888 |
| s6-b128 | SPARC-6 learning from 128 images per step instead of 64 (fewer, bigger steps: faster) | **86.4%** ± 0.9 | 87.0% / 85.5% / 86.2% / 85.8% / 87.5% | 0.373 | 96,277 | 99,462 | 0.321 | 0.90 | 868 |
| sparc-6 | SPARC-6: SPARC-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **86.1%** ± 0.3 | 86.0% / 86.0% / 85.7% / 86.3% / 86.5% | 0.374 | 96,276 | 99,977 | 0.483 | 0.89 | 861 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 84.9% | 86.5% | 87.4% |
| s6-fast | 84.0% | 86.2% | 86.9% |
| s6-w30 | 84.9% | 86.2% | 86.9% |
| s6-b128 | 84.3% | 85.7% | 86.4% |
| sparc-6 | 84.2% | 85.8% | 86.1% |
