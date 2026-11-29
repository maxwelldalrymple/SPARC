# Benchmark: SPARC-6 edges fashion vs basic networks (2026-11-03 03:43)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **87.4%** ± 0.2 | 87.4% / 87.5% / 87.2% / 87.2% / 87.8% | 0.339 | 99,747 | 99,580 | 0.012 | 0.88 | 878 |
| s6-lateral | SPARC-6 with connections within each layer too (20% of the pairs, nearest likeliest), as in cortex | **86.4%** ± 0.4 | 85.7% / 86.3% / 86.7% / 86.5% / 86.8% | 0.378 | 99,435 | 116,406 | 0.606 | 0.87 | 742 |
| s6-r90 | SPARC-6 whose personal space reaches 90 instead of 300 (only the nearest neighbours push) | **86.4%** ± 0.4 | 86.5% / 86.6% / 86.0% / 86.0% / 87.0% | 0.373 | 96,276 | 100,027 | 0.513 | 0.90 | 863 |
| s6-r150 | SPARC-6 whose personal space reaches 150 instead of 300 (half the outward shove on a layer's edge) | **86.3%** ± 0.6 | 87.1% / 86.2% / 85.8% / 85.8% / 86.9% | 0.374 | 96,276 | 100,003 | 0.531 | 0.90 | 863 |
| s6-lat-pull | SPARC-6 with both: connections within each layer, and half of the connections' pull kept | **86.2%** ± 0.5 | 86.0% / 86.2% / 86.1% / 85.9% / 87.2% | 0.375 | 99,436 | 116,484 | 0.557 | 0.87 | 740 |
| s6-pull | SPARC-6 keeping half of the connections' pull while the error moves the nodes (holds each layer together) | **86.2%** ± 0.9 | 86.3% / 85.1% / 86.4% / 85.8% / 87.6% | 0.376 | 96,276 | 100,058 | 0.477 | 0.90 | 862 |
| sparc-6 | SPARC-6: SPARC-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **86.1%** ± 0.3 | 86.0% / 86.0% / 85.7% / 86.3% / 86.5% | 0.374 | 96,276 | 99,977 | 0.483 | 0.89 | 861 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 84.9% | 86.5% | 87.4% |
| s6-lateral | 84.2% | 86.2% | 86.4% |
| s6-r90 | 84.5% | 86.0% | 86.4% |
| s6-r150 | 84.4% | 85.5% | 86.3% |
| s6-lat-pull | 84.0% | 85.7% | 86.2% |
| s6-pull | 84.4% | 85.5% | 86.2% |
| sparc-6 | 84.2% | 85.8% | 86.1% |
