# Benchmark: fovea-wide-fashion vs basic networks (2026-11-03 21:49)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| fov-move-w8 | Fovea test, fields 8 pixels wide: 36 fields, moving | **87.2%** ± 0.2 | 87.2% / 87.4% / 87.5% / 87.1% / 87.1% | 0.357 | 29,258 | 29,619 | 0.243 | 2.98 | 2,945 |
| fov-static-w8 | Fovea test, fields 8 pixels wide: 36 fields, frozen | **86.9%** ± 0.4 | 86.6% / 87.2% / 86.8% / 87.5% / 86.6% | 0.364 | 29,197 | 29,315 | 0.228 | 2.98 | 2,965 |
| fov-static-w5 | Fovea test, fields 5 pixels wide: 36 fields, frozen | **86.5%** ± 0.2 | 86.4% / 86.7% / 86.4% / 86.7% / 86.3% | 0.376 | 29,197 | 29,207 | 0.256 | 2.96 | 2,961 |
| fov-move-w5 | Fovea test, fields 5 pixels wide: 36 fields, moving | **86.4%** ± 0.8 | 85.5% / 86.8% / 85.5% / 87.1% / 86.9% | 0.375 | 29,251 | 29,463 | 0.244 | 2.95 | 2,931 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| fov-move-w8 | 82.3% | 84.9% | 86.2% | 86.3% | 86.9% | 87.0% | 87.2% | 87.3% | 87.2% |
| fov-static-w8 | 83.0% | 85.0% | 85.4% | 86.2% | 86.4% | 86.9% | 86.9% | 87.0% | 86.9% |
| fov-static-w5 | 81.1% | 83.9% | 84.8% | 85.7% | 85.8% | 86.2% | 86.3% | 86.4% | 86.5% |
| fov-move-w5 | 80.5% | 83.3% | 84.9% | 85.4% | 86.1% | 86.1% | 86.0% | 86.4% | 86.4% |
