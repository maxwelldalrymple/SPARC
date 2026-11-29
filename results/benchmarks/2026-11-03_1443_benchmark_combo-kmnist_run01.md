# Benchmark: combo-kmnist vs basic networks (2026-11-03 14:43)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **94.9%** ± 0.3 | 95.2% / 94.8% / 95.0% / 95.0% / 94.5% | 0.181 | 99,747 | 99,580 | 0.012 | 0.95 | 953 |
| s8-light-d50-long | SPARC-dev-8 with light-speed distance, 50% starting connections, 9 epochs, cooling rate | **94.2%** ± 0.2 | 94.0% / 94.0% / 94.4% / 94.2% / 94.2% | 0.235 | 97,544 | 99,701 | 0.193 | 0.97 | 944 |
| s8-light-long | SPARC-dev-8 with light-speed distance, trained 9 epochs with a cooling learning rate | **93.5%** ± 0.5 | 94.2% / 93.5% / 92.8% / 93.2% / 93.6% | 0.250 | 96,280 | 97,318 | 0.158 | 0.97 | 961 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | 90.8% | 92.9% | 93.7% | 94.4% | 94.4% | 94.8% | 94.9% | 94.9% | 94.9% |
| s8-light-d50-long | 89.5% | 91.5% | 92.5% | 93.4% | 93.5% | 93.9% | 94.0% | 94.1% | 94.2% |
| s8-light-long | 89.8% | 91.6% | 91.8% | 92.9% | 93.2% | 93.4% | 93.3% | 93.5% | 93.5% |
