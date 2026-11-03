# Benchmark: SPARC-5 gain3 kmnist vs basic networks (2026-11-03 01:22)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **93.5%** ± 0.3 | 93.4% / 93.7% / 93.8% / 93.7% / 93.0% | 0.215 | 99,747 | 99,580 | 0.010 | 0.94 | 939 |
| s5-gain4 | SPARC-5 with weaker signals (x0.4) | **91.9%** ± 0.6 | 92.3% / 92.0% / 92.2% / 90.8% / 92.0% | 0.283 | 96,272 | 99,606 | 0.441 | 0.95 | 922 |
| s5-gain5 | SPARC-5 with weaker signals (x0.5) | **91.6%** ± 0.2 | 91.7% / 91.5% / 91.9% / 91.5% / 91.3% | 0.291 | 96,274 | 99,953 | 0.487 | 0.95 | 916 |
| s5-gain3 | SPARC-5 with weaker signals (x0.3) | **91.4%** ± 0.3 | 91.5% / 91.3% / 91.8% / 90.8% / 91.3% | 0.283 | 96,268 | 99,221 | 0.538 | 0.95 | 921 |
| s5-gain | SPARC-5 with weaker signals (x0.6): the first layer no longer fires near flat out | **91.2%** ± 0.5 | 91.6% / 91.5% / 90.9% / 90.5% / 91.3% | 0.296 | 96,275 | 100,250 | 0.524 | 0.95 | 910 |
| sparc-5 | SPARC-5: SPARC-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine | **90.3%** ± 0.5 | 89.8% / 90.7% / 90.5% / 89.9% / 90.9% | 0.331 | 96,279 | 101,264 | 0.513 | 0.94 | 892 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 90.8% | 92.9% | 93.5% |
| s5-gain4 | 89.3% | 91.1% | 91.9% |
| s5-gain5 | 89.6% | 90.9% | 91.6% |
| s5-gain3 | 89.3% | 90.8% | 91.4% |
| s5-gain | 89.3% | 90.7% | 91.2% |
| sparc-5 | 88.4% | 89.6% | 90.3% |
