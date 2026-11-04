# Benchmark: fovea-wide-cifar10 vs basic networks (2026-11-03 21:54)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| fov-static-w8 | Fovea test, fields 8 pixels wide: 36 fields, frozen | **37.3%** ± 0.2 | 37.6% / 37.0% / 37.2% / 37.4% / 37.1% | 1.751 | 29,197 | 29,060 | 0.200 | 1.28 | 1,283 |
| fov-move-w8 | Fovea test, fields 8 pixels wide: 36 fields, moving | **36.3%** ± 1.1 | 36.8% / 36.0% / 38.0% / 35.0% / 35.7% | 1.763 | 29,258 | 29,264 | 0.196 | 1.24 | 1,240 |
| fov-static-w5 | Fovea test, fields 5 pixels wide: 36 fields, frozen | **35.9%** ± 1.5 | 36.8% / 37.6% / 35.1% / 36.3% / 33.8% | 1.780 | 29,197 | 28,992 | 0.192 | 1.23 | 1,239 |
| fov-move-w5 | Fovea test, fields 5 pixels wide: 36 fields, moving | **35.6%** ± 0.5 | 36.0% / 36.2% / 35.1% / 35.4% / 35.2% | 1.774 | 29,251 | 29,149 | 0.218 | 1.22 | 1,220 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| fov-static-w8 | 29.2% | 32.7% | 34.2% | 35.2% | 36.2% | 36.4% | 37.4% | 37.2% | 37.3% |
| fov-move-w8 | 28.4% | 32.0% | 33.1% | 34.5% | 34.4% | 35.8% | 36.4% | 36.6% | 36.3% |
| fov-static-w5 | 27.7% | 30.9% | 32.5% | 33.0% | 34.1% | 35.2% | 35.4% | 35.8% | 35.9% |
| fov-move-w5 | 28.2% | 30.6% | 32.3% | 33.6% | 33.8% | 35.3% | 35.3% | 35.6% | 35.6% |
