# Benchmark: combo-fashion vs basic networks (2026-11-03 14:41)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **88.7%** ± 0.2 | 88.4% / 88.8% / 88.7% / 88.9% / 88.8% | 0.304 | 99,747 | 99,580 | 0.011 | 0.89 | 891 |
| s8-light-d50-long | SPARC-dev-8 with light-speed distance, 50% starting connections, 9 epochs, cooling rate | **88.6%** ± 0.4 | 88.5% / 88.5% / 88.8% / 88.1% / 89.1% | 0.325 | 97,534 | 99,682 | 0.184 | 0.91 | 889 |
| s8-light-long | SPARC-dev-8 with light-speed distance, trained 9 epochs with a cooling learning rate | **88.4%** ± 0.4 | 88.2% / 89.0% / 88.3% / 87.9% / 88.7% | 0.331 | 96,280 | 97,359 | 0.147 | 0.92 | 908 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | 85.0% | 86.4% | 87.6% | 87.8% | 88.3% | 88.6% | 88.6% | 88.7% | 88.7% |
| s8-light-d50-long | 84.8% | 86.1% | 86.9% | 87.6% | 88.0% | 88.0% | 88.5% | 88.7% | 88.6% |
| s8-light-long | 84.3% | 86.0% | 86.8% | 88.0% | 88.0% | 88.0% | 88.5% | 88.4% | 88.4% |
