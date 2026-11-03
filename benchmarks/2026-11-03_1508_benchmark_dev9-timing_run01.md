# Benchmark: dev9-timing vs basic networks (2026-11-03 15:08)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **97.0%** ± 0.0 | 97.0% | 0.089 | 99,747 | 99,580 | 0.013 | 0.97 | 975 |
| sparc-9 | SPARC-dev-9: SPARC-dev-8 with light-speed distance (no falloff), 50% starting connections, 9 epochs, cooling rate | **96.9%** ± 0.0 | 96.9% | 0.108 | 97,577 | 98,744 | 0.065 | 0.99 | 981 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | 94.8% | 95.8% | 96.6% | 96.7% | 96.7% | 97.0% | 97.2% | 97.0% | 97.0% |
| sparc-9 | 94.8% | 95.5% | 96.1% | 96.2% | 96.7% | 96.5% | 97.1% | 97.0% | 96.9% |
