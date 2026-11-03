# Benchmark: SPARC-6 edges mnist vs basic networks (2026-11-03 03:35)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **96.3%** ± 0.3 | 96.5% / 96.6% / 96.0% / 95.9% / 96.5% | 0.119 | 99,747 | 99,580 | 0.010 | 0.97 | 967 |
| s6-r90 | SPARC-6 whose personal space reaches 90 instead of 300 (only the nearest neighbours push) | **95.8%** ± 0.3 | 96.0% / 95.4% / 95.5% / 96.0% / 96.2% | 0.155 | 96,268 | 98,900 | 0.519 | 1.00 | 969 |
| sparc-6 | SPARC-6: SPARC-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **95.7%** ± 0.7 | 95.8% / 95.2% / 94.9% / 95.9% / 96.6% | 0.152 | 96,268 | 98,823 | 0.491 | 0.99 | 968 |
| s6-r150 | SPARC-6 whose personal space reaches 150 instead of 300 (half the outward shove on a layer's edge) | **95.5%** ± 0.5 | 96.2% / 95.2% / 95.2% / 95.9% / 95.3% | 0.155 | 96,267 | 98,874 | 0.442 | 0.99 | 966 |
| s6-pull | SPARC-6 keeping half of the connections' pull while the error moves the nodes (holds each layer together) | **95.5%** ± 0.4 | 95.7% / 95.4% / 95.0% / 95.5% / 96.0% | 0.154 | 96,267 | 98,907 | 0.552 | 0.99 | 966 |
| s6-lat-pull | SPARC-6 with both: connections within each layer, and half of the connections' pull kept | **95.5%** ± 0.5 | 95.0% / 95.2% / 95.3% / 95.8% / 96.2% | 0.163 | 99,428 | 110,660 | 0.559 | 0.96 | 863 |
| s6-lateral | SPARC-6 with connections within each layer too (20% of the pairs, nearest likeliest), as in cortex | **95.5%** ± 0.2 | 95.7% / 95.5% / 95.0% / 95.5% / 95.7% | 0.161 | 99,428 | 110,683 | 0.560 | 0.96 | 863 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 94.7% | 95.8% | 96.3% |
| s6-r90 | 94.2% | 95.1% | 95.8% |
| sparc-6 | 94.3% | 95.3% | 95.7% |
| s6-r150 | 94.2% | 95.3% | 95.5% |
| s6-pull | 94.4% | 95.3% | 95.5% |
| s6-lat-pull | 93.7% | 95.1% | 95.5% |
| s6-lateral | 93.9% | 95.0% | 95.5% |
