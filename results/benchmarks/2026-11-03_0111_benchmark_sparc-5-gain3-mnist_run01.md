# Benchmark: SPARC-5 gain3 mnist vs basic networks (2026-11-03 01:11)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **96.3%** ± 0.3 | 96.5% / 96.6% / 96.0% / 95.9% / 96.5% | 0.119 | 99,747 | 99,580 | 0.013 | 0.97 | 967 |
| s5-gain3 | SPARC-5 with weaker signals (x0.3) | **95.8%** ± 0.4 | 96.1% / 95.5% / 95.5% / 95.5% / 96.4% | 0.154 | 96,262 | 98,508 | 0.432 | 0.99 | 972 |
| s5-gain4 | SPARC-5 with weaker signals (x0.4) | **95.7%** ± 0.7 | 95.8% / 95.2% / 94.9% / 95.9% / 96.6% | 0.152 | 96,268 | 98,823 | 0.429 | 0.99 | 968 |
| s5-gain5 | SPARC-5 with weaker signals (x0.5) | **95.5%** ± 0.3 | 95.4% / 95.3% / 95.2% / 95.5% / 96.0% | 0.156 | 96,270 | 99,076 | 0.428 | 0.99 | 964 |
| s5-gain | SPARC-5 with weaker signals (x0.6): the first layer no longer fires near flat out | **95.4%** ± 0.2 | 95.6% / 95.0% / 95.3% / 95.5% / 95.6% | 0.167 | 96,272 | 99,291 | 0.457 | 0.99 | 961 |
| sparc-5 | SPARC-5: SPARC-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine | **95.1%** ± 0.3 | 94.8% / 95.5% / 95.1% / 95.1% / 94.8% | 0.180 | 96,277 | 100,244 | 0.497 | 0.99 | 948 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 94.7% | 95.8% | 96.3% |
| s5-gain3 | 93.9% | 95.1% | 95.8% |
| s5-gain4 | 94.3% | 95.3% | 95.7% |
| s5-gain5 | 94.1% | 95.1% | 95.5% |
| s5-gain | 94.3% | 95.2% | 95.4% |
| sparc-5 | 93.7% | 94.8% | 95.1% |
