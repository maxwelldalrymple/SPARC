# Benchmark: SPARC-6 speed kmnist vs basic networks (2026-11-03 02:52)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **93.5%** ± 0.3 | 93.4% / 93.7% / 93.8% / 93.7% / 93.0% | 0.215 | 99,747 | 99,580 | 0.013 | 0.94 | 939 |
| s6-w30 | SPARC-6 looking at each image for 30 ms instead of 60 (half the simulated time: faster) | **92.0%** ± 0.4 | 92.6% / 92.0% / 91.8% / 91.6% / 92.2% | 0.267 | 96,273 | 97,565 | 0.278 | 0.96 | 943 |
| sparc-6 | SPARC-6: SPARC-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **91.9%** ± 0.6 | 92.3% / 92.0% / 92.2% / 90.8% / 92.0% | 0.283 | 96,272 | 99,606 | 0.462 | 0.95 | 922 |
| s6-fast | SPARC-6 with both: 128 images per step and 30 ms per image | **91.7%** ± 0.4 | 92.4% / 91.4% / 91.5% / 91.5% / 91.6% | 0.283 | 96,274 | 97,376 | 0.179 | 0.95 | 942 |
| s6-b128 | SPARC-6 learning from 128 images per step instead of 64 (fewer, bigger steps: faster) | **91.4%** ± 0.4 | 91.3% / 90.8% / 91.4% / 91.8% / 91.5% | 0.287 | 96,272 | 99,146 | 0.324 | 0.95 | 922 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 90.8% | 92.9% | 93.5% |
| s6-w30 | 89.3% | 91.1% | 92.0% |
| sparc-6 | 89.3% | 91.1% | 91.9% |
| s6-fast | 88.4% | 90.9% | 91.7% |
| s6-b128 | 88.5% | 90.8% | 91.4% |
