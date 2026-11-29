# Benchmark: SPARC-5 fixes kmnist vs basic networks (2026-11-02 22:44)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **93.6%** ± 0.2 | 93.4% / 93.7% / 93.8% | 0.208 | 99,747 | 99,580 | 0.012 | 0.94 | 940 |
| s5-gain | SPARC-5 with weaker signals (x0.6): the first layer no longer fires near flat out | **91.3%** ± 0.4 | 91.6% / 91.5% / 90.9% | 0.297 | 96,297 | 100,366 | 0.484 | 0.95 | 910 |
| s5-cap | SPARC-5 whose keep-alive rule also caps every neuron at 100 Hz (no always-on neurons) | **91.1%** ± 0.3 | 90.9% / 91.4% / 91.0% | 0.322 | 96,301 | 101,312 | 0.488 | 0.95 | 899 |
| s5-dense | SPARC-5 starting with 50% of possible connections instead of 20% | **91.0%** ± 0.6 | 90.8% / 91.6% / 90.6% | 0.317 | 97,541 | 107,884 | 0.463 | 0.93 | 844 |
| sparc-5 | SPARC-5: SPARC-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine | **90.3%** ± 0.5 | 89.8% / 90.7% / 90.5% | 0.330 | 96,301 | 101,346 | 0.460 | 0.94 | 891 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 90.8% | 93.1% | 93.6% |
| s5-gain | 89.3% | 90.8% | 91.3% |
| s5-cap | 89.1% | 89.8% | 91.1% |
| s5-dense | 88.6% | 89.8% | 91.0% |
| sparc-5 | 88.2% | 89.9% | 90.3% |
