# Benchmark: SPARC-5 gain3 fashion vs basic networks (2026-11-03 01:16)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **87.4%** ± 0.2 | 87.4% / 87.5% / 87.2% / 87.2% / 87.8% | 0.339 | 99,747 | 99,580 | 0.011 | 0.88 | 878 |
| s5-gain3 | SPARC-5 with weaker signals (x0.3) | **86.4%** ± 0.5 | 86.5% / 86.2% / 86.5% / 85.8% / 87.1% | 0.375 | 96,275 | 99,570 | 0.535 | 0.90 | 868 |
| s5-gain | SPARC-5 with weaker signals (x0.6): the first layer no longer fires near flat out | **86.2%** ± 0.5 | 86.5% / 85.8% / 86.0% / 85.9% / 86.9% | 0.382 | 96,278 | 100,630 | 0.450 | 0.90 | 857 |
| s5-gain4 | SPARC-5 with weaker signals (x0.4) | **86.1%** ± 0.3 | 86.0% / 86.0% / 85.7% / 86.3% / 86.5% | 0.374 | 96,276 | 99,977 | 0.442 | 0.89 | 861 |
| s5-gain5 | SPARC-5 with weaker signals (x0.5) | **86.1%** ± 0.7 | 86.0% / 86.8% / 85.8% / 85.0% / 86.8% | 0.383 | 96,277 | 100,317 | 0.437 | 0.89 | 858 |
| sparc-5 | SPARC-5: SPARC-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine | **85.0%** ± 0.4 | 85.7% / 84.9% / 85.0% / 84.6% / 85.0% | 0.423 | 96,288 | 101,835 | 0.449 | 0.88 | 835 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 84.9% | 86.5% | 87.4% |
| s5-gain3 | 84.2% | 85.8% | 86.4% |
| s5-gain | 83.8% | 85.5% | 86.2% |
| s5-gain4 | 84.2% | 85.8% | 86.1% |
| s5-gain5 | 84.2% | 85.4% | 86.1% |
| sparc-5 | 83.3% | 84.7% | 85.0% |
