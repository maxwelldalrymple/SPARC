# Benchmark: SPARC-5 gain3 organamnist vs basic networks (2026-11-03 01:28)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **89.9%** ± 0.4 | 90.0% / 89.2% / 90.2% / 90.0% / 90.0% | 0.314 | 99,784 | 99,616 | 0.011 | 0.90 | 902 |
| s5-gain5 | SPARC-5 with weaker signals (x0.5) | **88.9%** ± 1.1 | 89.1% / 89.0% / 87.2% / 88.8% / 90.1% | 0.355 | 96,289 | 99,695 | 0.442 | 0.92 | 891 |
| s5-gain4 | SPARC-5 with weaker signals (x0.4) | **88.7%** ± 0.8 | 88.4% / 88.3% / 88.0% / 88.7% / 90.0% | 0.358 | 96,288 | 99,317 | 0.454 | 0.92 | 893 |
| s5-gain | SPARC-5 with weaker signals (x0.6): the first layer no longer fires near flat out | **88.6%** ± 0.8 | 89.0% / 87.5% / 88.8% / 88.0% / 89.5% | 0.354 | 96,290 | 100,001 | 0.438 | 0.92 | 886 |
| s5-gain3 | SPARC-5 with weaker signals (x0.3) | **88.3%** ± 1.0 | 88.4% / 88.5% / 87.5% / 87.4% / 89.9% | 0.363 | 96,289 | 98,956 | 0.509 | 0.92 | 893 |
| sparc-5 | SPARC-5: SPARC-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine | **86.5%** ± 0.9 | 86.6% / 87.0% / 86.0% / 85.2% / 87.6% | 0.414 | 96,296 | 101,148 | 0.447 | 0.90 | 855 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 80.3% | 86.8% | 89.9% |
| s5-gain5 | 81.9% | 86.5% | 88.9% |
| s5-gain4 | 81.1% | 86.2% | 88.7% |
| s5-gain | 81.4% | 86.0% | 88.6% |
| s5-gain3 | 80.1% | 85.8% | 88.3% |
| sparc-5 | 80.3% | 85.2% | 86.5% |
