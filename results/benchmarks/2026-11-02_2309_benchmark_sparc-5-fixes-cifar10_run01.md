# Benchmark: SPARC-5 fixes cifar10 vs basic networks (2026-11-02 23:09)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **41.5%** ± 0.2 | 41.8% / 41.4% / 41.5% | 1.669 | 99,747 | 99,580 | 0.010 | 0.42 | 417 |
| s5-gain | SPARC-5 with weaker signals (x0.6): the first layer no longer fires near flat out | **34.5%** ± 1.0 | 33.8% / 34.0% / 35.6% | 1.860 | 96,299 | 100,030 | 0.426 | 0.36 | 345 |
| sparc-5 | SPARC-5: SPARC-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine | **31.9%** ± 1.6 | 32.1% / 30.2% / 33.5% | 1.920 | 96,312 | 101,383 | 0.474 | 0.33 | 315 |
| s5-dense | SPARC-5 starting with 50% of possible connections instead of 20% | **31.8%** ± 1.2 | 30.4% / 32.6% / 32.5% | 1.923 | 97,562 | 107,700 | 0.483 | 0.33 | 295 |
| s5-cap | SPARC-5 whose keep-alive rule also caps every neuron at 100 Hz (no always-on neurons) | **31.5%** ± 1.2 | 31.1% / 30.6% / 32.9% | 1.933 | 96,312 | 101,355 | 0.465 | 0.33 | 311 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 36.5% | 39.2% | 41.5% |
| s5-gain | 31.4% | 32.7% | 34.5% |
| sparc-5 | 30.3% | 29.9% | 31.9% |
| s5-dense | 30.6% | 31.3% | 31.8% |
| s5-cap | 30.3% | 30.8% | 31.5% |
