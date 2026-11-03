# Benchmark: SPARC-6 edges kmnist vs basic networks (2026-11-03 03:51)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **93.5%** ± 0.3 | 93.4% / 93.7% / 93.8% / 93.7% / 93.0% | 0.215 | 99,747 | 99,580 | 0.013 | 0.94 | 939 |
| s6-pull | SPARC-6 keeping half of the connections' pull while the error moves the nodes (holds each layer together) | **92.1%** ± 0.5 | 92.4% / 92.2% / 92.2% / 91.2% / 92.5% | 0.277 | 96,272 | 99,632 | 0.541 | 0.96 | 924 |
| s6-r150 | SPARC-6 whose personal space reaches 150 instead of 300 (half the outward shove on a layer's edge) | **91.9%** ± 0.6 | 92.6% / 92.5% / 91.3% / 91.5% / 91.8% | 0.280 | 96,272 | 99,655 | 0.446 | 0.96 | 923 |
| s6-r90 | SPARC-6 whose personal space reaches 90 instead of 300 (only the nearest neighbours push) | **91.9%** ± 0.4 | 92.5% / 91.5% / 91.8% / 91.5% / 92.2% | 0.280 | 96,273 | 99,666 | 0.499 | 0.95 | 922 |
| sparc-6 | SPARC-6: SPARC-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **91.9%** ± 0.6 | 92.3% / 92.0% / 92.2% / 90.8% / 92.0% | 0.283 | 96,272 | 99,606 | 0.462 | 0.95 | 922 |
| s6-lat-pull | SPARC-6 with both: connections within each layer, and half of the connections' pull kept | **91.1%** ± 0.6 | 91.0% / 91.7% / 91.0% / 90.1% / 91.7% | 0.303 | 99,432 | 113,571 | 0.563 | 0.92 | 802 |
| s6-lateral | SPARC-6 with connections within each layer too (20% of the pairs, nearest likeliest), as in cortex | **91.1%** ± 0.7 | 91.3% / 92.2% / 90.6% / 90.3% / 91.0% | 0.309 | 99,432 | 113,637 | 0.582 | 0.92 | 802 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 90.8% | 92.9% | 93.5% |
| s6-pull | 89.5% | 91.0% | 92.1% |
| s6-r150 | 89.6% | 91.2% | 91.9% |
| s6-r90 | 89.5% | 91.0% | 91.9% |
| sparc-6 | 89.3% | 91.1% | 91.9% |
| s6-lat-pull | 88.7% | 90.6% | 91.1% |
| s6-lateral | 88.6% | 90.5% | 91.1% |
