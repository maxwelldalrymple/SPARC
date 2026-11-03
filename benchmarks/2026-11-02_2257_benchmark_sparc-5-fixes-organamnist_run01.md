# Benchmark: SPARC-5 fixes organamnist vs basic networks (2026-11-02 22:57)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **89.8%** ± 0.5 | 90.0% / 89.2% / 90.2% | 0.315 | 99,784 | 99,616 | 0.011 | 0.90 | 902 |
| s5-gain | SPARC-5 with weaker signals (x0.6): the first layer no longer fires near flat out | **88.4%** ± 0.8 | 89.0% / 87.5% / 88.8% | 0.354 | 96,313 | 100,191 | 0.439 | 0.92 | 882 |
| sparc-5 | SPARC-5: SPARC-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine | **86.5%** ± 0.5 | 86.6% / 87.0% / 86.0% | 0.420 | 96,322 | 101,306 | 0.449 | 0.90 | 854 |
| s5-dense | SPARC-5 starting with 50% of possible connections instead of 20% | **86.3%** ± 0.9 | 86.1% / 87.4% / 85.6% | 0.432 | 97,572 | 107,769 | 0.463 | 0.88 | 801 |
| s5-cap | SPARC-5 whose keep-alive rule also caps every neuron at 100 Hz (no always-on neurons) | **85.3%** ± 1.2 | 86.7% / 84.5% / 84.8% | 0.458 | 96,322 | 101,209 | 0.464 | 0.89 | 843 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 80.3% | 87.1% | 89.8% |
| s5-gain | 81.5% | 85.8% | 88.4% |
| sparc-5 | 80.6% | 85.0% | 86.5% |
| s5-dense | 81.1% | 85.1% | 86.3% |
| s5-cap | 81.2% | 84.6% | 85.3% |
