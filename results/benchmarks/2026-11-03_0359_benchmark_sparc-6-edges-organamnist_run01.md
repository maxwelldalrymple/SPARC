# Benchmark: SPARC-6 edges organamnist vs basic networks (2026-11-03 03:59)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **89.9%** ± 0.4 | 90.0% / 89.2% / 90.2% / 90.0% / 90.0% | 0.314 | 99,784 | 99,616 | 0.011 | 0.90 | 902 |
| s6-r90 | SPARC-6 whose personal space reaches 90 instead of 300 (only the nearest neighbours push) | **88.8%** ± 1.1 | 89.6% / 88.8% / 88.2% / 87.2% / 90.0% | 0.356 | 96,302 | 99,388 | 0.486 | 0.92 | 893 |
| sparc-6 | SPARC-6: SPARC-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **88.7%** ± 0.8 | 88.4% / 88.3% / 88.0% / 88.7% / 90.0% | 0.358 | 96,288 | 99,317 | 0.410 | 0.92 | 893 |
| s6-r150 | SPARC-6 whose personal space reaches 150 instead of 300 (half the outward shove on a layer's edge) | **88.4%** ± 0.7 | 88.3% / 88.3% / 88.8% / 87.4% / 89.0% | 0.367 | 96,292 | 99,359 | 0.570 | 0.92 | 890 |
| s6-pull | SPARC-6 keeping half of the connections' pull while the error moves the nodes (holds each layer together) | **88.3%** ± 0.8 | 89.5% / 88.2% / 87.5% / 87.7% / 88.5% | 0.362 | 96,291 | 99,365 | 0.539 | 0.92 | 889 |
| s6-lateral | SPARC-6 with connections within each layer too (20% of the pairs, nearest likeliest), as in cortex | **88.0%** ± 1.2 | 86.9% / 87.6% / 88.8% / 87.1% / 89.8% | 0.377 | 99,448 | 113,448 | 0.544 | 0.89 | 776 |
| s6-lat-pull | SPARC-6 with both: connections within each layer, and half of the connections' pull kept | **87.7%** ± 1.2 | 87.1% / 86.6% / 87.9% / 87.2% / 89.6% | 0.386 | 99,450 | 113,234 | 0.500 | 0.88 | 774 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 80.3% | 86.8% | 89.9% |
| s6-r90 | 81.5% | 86.1% | 88.8% |
| sparc-6 | 81.1% | 86.2% | 88.7% |
| s6-r150 | 80.8% | 86.4% | 88.4% |
| s6-pull | 80.8% | 86.1% | 88.3% |
| s6-lateral | 81.1% | 85.9% | 88.0% |
| s6-lat-pull | 81.0% | 86.0% | 87.7% |
