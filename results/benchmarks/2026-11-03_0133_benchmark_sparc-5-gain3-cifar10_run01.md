# Benchmark: SPARC-5 gain3 cifar10 vs basic networks (2026-11-03 01:33)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **41.7%** ± 0.3 | 41.8% / 41.4% / 41.5% / 41.5% / 42.2% | 1.671 | 99,747 | 99,580 | 0.010 | 0.42 | 419 |
| s5-gain3 | SPARC-5 with weaker signals (x0.3) | **35.5%** ± 0.4 | 35.2% / 35.5% / 35.5% / 36.1% / 35.2% | 1.817 | 96,273 | 98,834 | 0.528 | 0.37 | 360 |
| s5-gain4 | SPARC-5 with weaker signals (x0.4) | **35.1%** ± 0.8 | 35.5% / 36.1% / 35.2% / 34.2% / 34.5% | 1.828 | 96,274 | 99,255 | 0.465 | 0.36 | 354 |
| s5-gain5 | SPARC-5 with weaker signals (x0.5) | **34.9%** ± 0.9 | 35.6% / 34.8% / 34.6% / 33.5% / 35.9% | 1.838 | 96,275 | 99,624 | 0.458 | 0.36 | 350 |
| s5-gain | SPARC-5 with weaker signals (x0.6): the first layer no longer fires near flat out | **34.6%** ± 0.8 | 33.8% / 34.0% / 35.6% / 34.3% / 35.2% | 1.864 | 96,277 | 99,872 | 0.459 | 0.36 | 346 |
| sparc-5 | SPARC-5: SPARC-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine | **32.0%** ± 1.8 | 32.1% / 30.2% / 33.5% / 30.2% / 34.2% | 1.920 | 96,287 | 101,231 | 0.455 | 0.33 | 317 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 36.2% | 39.4% | 41.7% |
| s5-gain3 | 30.9% | 33.6% | 35.5% |
| s5-gain4 | 32.3% | 34.2% | 35.1% |
| s5-gain5 | 31.2% | 33.7% | 34.9% |
| s5-gain | 31.2% | 32.6% | 34.6% |
| sparc-5 | 29.8% | 30.1% | 32.0% |
