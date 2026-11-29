# Benchmark: SPARC-5 fixes mnist vs basic networks (2026-11-02 22:19)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **96.4%** ± 0.3 | 96.5% / 96.6% / 96.0% | 0.118 | 99,747 | 99,580 | 0.017 | 0.97 | 968 |
| s5-gain | SPARC-5 with weaker signals (x0.6): the first layer no longer fires near flat out | **95.3%** ± 0.3 | 95.6% / 95.0% / 95.3% | 0.168 | 96,295 | 99,404 | 0.437 | 0.99 | 959 |
| sparc-5 | SPARC-5: SPARC-4 with a softer surrogate gradient (slope 5); pair with --lr-decay cosine | **95.1%** ± 0.3 | 94.8% / 95.5% / 95.1% | 0.181 | 96,300 | 100,392 | 0.474 | 0.99 | 948 |
| s5-cap | SPARC-5 whose keep-alive rule also caps every neuron at 100 Hz (no always-on neurons) | **94.9%** ± 0.6 | 95.2% / 95.3% / 94.2% | 0.182 | 96,300 | 100,272 | 0.449 | 0.99 | 947 |
| s5-dense | SPARC-5 starting with 50% of possible connections instead of 20% | **94.9%** ± 0.1 | 94.9% / 94.8% / 95.0% | 0.188 | 97,539 | 105,581 | 0.469 | 0.97 | 899 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 94.6% | 95.8% | 96.4% |
| s5-gain | 94.4% | 95.1% | 95.3% |
| sparc-5 | 93.5% | 94.8% | 95.1% |
| s5-cap | 93.3% | 94.6% | 94.9% |
| s5-dense | 93.9% | 95.1% | 94.9% |
