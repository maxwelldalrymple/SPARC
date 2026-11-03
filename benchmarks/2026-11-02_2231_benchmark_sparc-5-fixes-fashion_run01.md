# Benchmark: SPARC-5 fixes fashion vs basic networks (2026-11-02 22:31)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **87.4%** ± 0.1 | 87.4% / 87.5% / 87.2% | 0.342 | 99,747 | 99,580 | 0.010 | 0.88 | 877 |
| s5-gain | SPARC-5 with weaker signals (x0.6): the first layer no longer fires near flat out | **86.1%** ± 0.4 | 86.5% / 85.8% / 86.0% | 0.387 | 96,300 | 100,758 | 0.486 | 0.89 | 854 |
| s5-cap | SPARC-5 whose keep-alive rule also caps every neuron at 100 Hz (no always-on neurons) | **85.5%** ± 0.7 | 86.2% / 85.4% / 84.9% | 0.405 | 96,310 | 101,755 | 0.485 | 0.89 | 840 |
| sparc-5 | SPARC-5: SPARC-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine | **85.2%** ± 0.4 | 85.7% / 84.9% / 85.0% | 0.416 | 96,310 | 101,959 | 0.469 | 0.88 | 835 |
| s5-dense | SPARC-5 starting with 50% of possible connections instead of 20% | **85.1%** ± 0.6 | 84.9% / 85.9% / 84.7% | 0.408 | 97,548 | 109,001 | 0.524 | 0.87 | 781 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 85.0% | 86.3% | 87.4% |
| s5-gain | 84.0% | 85.3% | 86.1% |
| s5-cap | 83.7% | 84.5% | 85.5% |
| sparc-5 | 83.4% | 84.4% | 85.2% |
| s5-dense | 84.1% | 84.8% | 85.1% |
