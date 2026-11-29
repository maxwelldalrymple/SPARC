# Benchmark: fovea-wide-kmnist vs basic networks (2026-11-03 21:51)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| fov-move-w8 | Fovea test, fields 8 pixels wide: 36 fields, moving | **91.1%** ± 0.7 | 90.4% / 91.7% / 90.5% / 91.8% / 91.0% | 0.320 | 29,263 | 29,627 | 0.185 | 3.11 | 3,074 |
| fov-static-w8 | Fovea test, fields 8 pixels wide: 36 fields, frozen | **90.7%** ± 0.8 | 90.0% / 90.5% / 90.0% / 91.2% / 91.8% | 0.315 | 29,197 | 29,315 | 0.213 | 3.11 | 3,094 |
| fov-move-w5 | Fovea test, fields 5 pixels wide: 36 fields, moving | **90.4%** ± 0.8 | 90.3% / 90.8% / 91.5% / 90.5% / 89.1% | 0.325 | 29,260 | 29,457 | 0.228 | 3.09 | 3,070 |
| fov-static-w5 | Fovea test, fields 5 pixels wide: 36 fields, frozen | **89.1%** ± 0.7 | 88.1% / 89.0% / 88.8% / 89.8% / 89.5% | 0.373 | 29,197 | 29,212 | 0.192 | 3.05 | 3,049 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| fov-move-w8 | 86.0% | 88.1% | 89.3% | 89.9% | 90.6% | 90.8% | 90.9% | 90.9% | 91.1% |
| fov-static-w8 | 85.7% | 88.5% | 89.0% | 89.7% | 89.8% | 90.4% | 90.6% | 90.8% | 90.7% |
| fov-move-w5 | 83.3% | 87.1% | 88.1% | 89.2% | 89.5% | 90.0% | 90.0% | 90.1% | 90.4% |
| fov-static-w5 | 82.8% | 86.1% | 87.2% | 88.1% | 88.6% | 88.7% | 89.0% | 89.2% | 89.1% |
