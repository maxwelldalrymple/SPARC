# Benchmark: fovea-wide-mnist vs basic networks (2026-11-03 21:46)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| fov-move-w5 | Fovea test, fields 5 pixels wide: 36 fields, moving | **95.8%** ± 0.3 | 95.8% / 95.3% / 96.1% / 95.7% / 96.1% | 0.145 | 29,268 | 29,497 | 0.342 | 3.27 | 3,248 |
| fov-move-w8 | Fovea test, fields 8 pixels wide: 36 fields, moving | **95.7%** ± 0.4 | 95.8% / 95.9% / 95.7% / 96.0% / 95.0% | 0.149 | 29,279 | 29,636 | 0.323 | 3.27 | 3,228 |
| fov-static-w8 | Fovea test, fields 8 pixels wide: 36 fields, frozen | **95.6%** ± 0.1 | 95.6% / 95.8% / 95.5% / 95.5% / 95.5% | 0.154 | 29,197 | 29,221 | 0.320 | 3.27 | 3,270 |
| fov-static-w5 | Fovea test, fields 5 pixels wide: 36 fields, frozen | **95.3%** ± 0.5 | 95.3% / 94.5% / 95.8% / 95.5% / 95.7% | 0.163 | 29,197 | 29,141 | 0.303 | 3.27 | 3,272 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| fov-move-w5 | 92.5% | 94.1% | 94.8% | 95.2% | 95.5% | 95.7% | 95.8% | 95.8% | 95.8% |
| fov-move-w8 | 92.7% | 94.1% | 94.6% | 95.0% | 95.4% | 95.5% | 95.6% | 95.7% | 95.7% |
| fov-static-w8 | 92.5% | 93.8% | 94.7% | 95.0% | 95.5% | 95.6% | 95.6% | 95.6% | 95.6% |
| fov-static-w5 | 91.2% | 93.2% | 93.8% | 94.6% | 94.8% | 95.0% | 95.2% | 95.3% | 95.3% |
