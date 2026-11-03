# Benchmark: combo-organamnist vs basic networks (2026-11-03 14:46)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s8-light-d50-long | SPARC-dev-8 with light-speed distance, 50% starting connections, 9 epochs, cooling rate | **94.3%** ± 0.4 | 94.4% / 94.0% / 94.7% / 93.8% / 94.7% | 0.195 | 97,573 | 99,328 | 0.202 | 0.97 | 950 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **93.6%** ± 0.4 | 93.3% / 93.5% / 94.2% / 93.6% / 93.3% | 0.206 | 99,784 | 99,616 | 0.011 | 0.94 | 940 |
| s8-light-long | SPARC-dev-8 with light-speed distance, trained 9 epochs with a cooling learning rate | **93.5%** ± 1.1 | 94.2% / 94.5% / 93.2% / 91.8% / 94.0% | 0.220 | 96,308 | 97,167 | 0.162 | 0.97 | 962 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s8-light-d50-long | 82.0% | 87.7% | 90.2% | 91.9% | 92.9% | 93.8% | 94.2% | 94.3% | 94.3% |
| mlp-w2 | 80.2% | 86.7% | 89.9% | 91.3% | 92.4% | 93.1% | 93.6% | 93.6% | 93.6% |
| s8-light-long | 79.9% | 87.0% | 89.3% | 91.3% | 92.3% | 93.0% | 93.3% | 93.5% | 93.5% |
