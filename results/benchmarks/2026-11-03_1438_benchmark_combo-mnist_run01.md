# Benchmark: combo-mnist vs basic networks (2026-11-03 14:38)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s8-light-d50-long | SPARC-dev-8 with light-speed distance, 50% starting connections, 9 epochs, cooling rate | **96.9%** ± 0.4 | 96.9% / 97.0% / 96.7% / 96.5% / 97.5% | 0.112 | 97,531 | 98,880 | 0.179 | 0.99 | 980 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **96.8%** ± 0.2 | 97.0% / 97.0% / 96.5% / 96.7% / 97.0% | 0.097 | 99,747 | 99,580 | 0.010 | 0.97 | 972 |
| s8-light-long | SPARC-dev-8 with light-speed distance, trained 9 epochs with a cooling learning rate | **96.5%** ± 0.2 | 96.8% / 96.4% / 96.7% / 96.4% / 96.4% | 0.127 | 96,276 | 96,939 | 0.135 | 1.00 | 996 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s8-light-d50-long | 94.5% | 95.2% | 96.0% | 95.9% | 96.5% | 96.7% | 97.0% | 96.9% | 96.9% |
| mlp-w2 | 94.7% | 95.8% | 96.4% | 96.5% | 96.7% | 96.9% | 96.9% | 96.8% | 96.8% |
| s8-light-long | 93.9% | 95.1% | 95.9% | 96.0% | 96.5% | 96.5% | 96.6% | 96.5% | 96.5% |
