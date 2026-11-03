# Benchmark: SPARC-6 speed cifar10 vs basic networks (2026-11-03 03:20)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **41.7%** ± 0.3 | 41.8% / 41.4% / 41.5% / 41.5% / 42.2% | 1.671 | 99,747 | 99,580 | 0.011 | 0.42 | 419 |
| s6-fast | SPARC-6 with both: 128 images per step and 30 ms per image | **36.6%** ± 0.6 | 37.5% / 36.8% / 36.4% / 35.9% / 36.4% | 1.795 | 96,277 | 97,063 | 0.168 | 0.38 | 377 |
| s6-w30 | SPARC-6 looking at each image for 30 ms instead of 60 (half the simulated time: faster) | **36.6%** ± 0.8 | 36.6% / 37.7% / 35.6% / 36.1% / 36.9% | 1.790 | 96,277 | 97,252 | 0.295 | 0.38 | 376 |
| s6-b128 | SPARC-6 learning from 128 images per step instead of 64 (fewer, bigger steps: faster) | **35.1%** ± 1.0 | 36.5% / 34.4% / 35.8% / 34.6% / 34.2% | 1.822 | 96,275 | 98,819 | 0.299 | 0.36 | 355 |
| sparc-6 | SPARC-6: SPARC-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **35.1%** ± 0.8 | 35.5% / 36.1% / 35.2% / 34.2% / 34.5% | 1.828 | 96,274 | 99,255 | 0.456 | 0.36 | 354 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 36.2% | 39.4% | 41.7% |
| s6-fast | 31.8% | 35.0% | 36.6% |
| s6-w30 | 32.9% | 34.9% | 36.6% |
| s6-b128 | 30.2% | 33.9% | 35.1% |
| sparc-6 | 32.3% | 34.2% | 35.1% |
