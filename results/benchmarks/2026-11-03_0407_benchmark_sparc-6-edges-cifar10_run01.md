# Benchmark: SPARC-6 edges cifar10 vs basic networks (2026-11-03 04:07)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **41.7%** ± 0.3 | 41.8% / 41.4% / 41.5% / 41.5% / 42.2% | 1.671 | 99,747 | 99,580 | 0.011 | 0.42 | 419 |
| s6-r150 | SPARC-6 whose personal space reaches 150 instead of 300 (half the outward shove on a layer's edge) | **35.9%** ± 0.9 | 35.5% / 36.8% / 35.4% / 34.8% / 36.9% | 1.829 | 96,276 | 99,243 | 0.492 | 0.37 | 362 |
| s6-pull | SPARC-6 keeping half of the connections' pull while the error moves the nodes (holds each layer together) | **35.8%** ± 1.4 | 37.8% / 34.0% / 36.0% / 35.3% / 35.6% | 1.822 | 96,274 | 99,259 | 0.519 | 0.37 | 360 |
| s6-r90 | SPARC-6 whose personal space reaches 90 instead of 300 (only the nearest neighbours push) | **35.2%** ± 0.7 | 36.1% / 35.4% / 34.3% / 35.0% / 35.0% | 1.826 | 96,278 | 99,262 | 0.507 | 0.37 | 354 |
| sparc-6 | SPARC-6: SPARC-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **35.1%** ± 0.8 | 35.5% / 36.1% / 35.2% / 34.2% / 34.5% | 1.828 | 96,274 | 99,255 | 0.456 | 0.36 | 354 |
| s6-lateral | SPARC-6 with connections within each layer too (20% of the pairs, nearest likeliest), as in cortex | **34.4%** ± 1.5 | 32.9% / 36.2% / 33.4% / 35.5% / 33.8% | 1.859 | 99,434 | 115,313 | 0.632 | 0.35 | 298 |
| s6-lat-pull | SPARC-6 with both: connections within each layer, and half of the connections' pull kept | **34.2%** ± 1.0 | 34.9% / 33.4% / 34.4% / 32.9% / 35.3% | 1.858 | 99,435 | 116,181 | 0.563 | 0.34 | 294 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 36.2% | 39.4% | 41.7% |
| s6-r150 | 30.8% | 34.5% | 35.9% |
| s6-pull | 31.4% | 33.5% | 35.8% |
| s6-r90 | 31.3% | 33.9% | 35.2% |
| sparc-6 | 32.3% | 34.2% | 35.1% |
| s6-lateral | 31.2% | 32.7% | 34.4% |
| s6-lat-pull | 30.9% | 32.8% | 34.2% |
