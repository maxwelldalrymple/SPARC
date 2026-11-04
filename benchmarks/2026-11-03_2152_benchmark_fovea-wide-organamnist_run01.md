# Benchmark: fovea-wide-organamnist vs basic networks (2026-11-03 21:52)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| fov-move-w8 | Fovea test, fields 8 pixels wide: 36 fields, moving | **85.2%** ± 0.8 | 84.0% / 85.4% / 86.1% / 85.8% / 85.0% | 0.452 | 29,274 | 29,372 | 0.211 | 2.91 | 2,902 |
| fov-static-w8 | Fovea test, fields 8 pixels wide: 36 fields, frozen | **85.2%** ± 0.9 | 83.5% / 85.2% / 85.7% / 85.8% / 85.5% | 0.465 | 29,220 | 29,178 | 0.200 | 2.91 | 2,918 |
| fov-move-w5 | Fovea test, fields 5 pixels wide: 36 fields, moving | **82.5%** ± 0.9 | 81.2% / 82.5% / 83.1% / 83.4% / 82.5% | 0.524 | 29,274 | 29,283 | 0.206 | 2.82 | 2,818 |
| fov-static-w5 | Fovea test, fields 5 pixels wide: 36 fields, frozen | **80.8%** ± 1.1 | 80.8% / 81.0% / 78.9% / 82.0% / 81.3% | 0.563 | 29,220 | 29,100 | 0.190 | 2.77 | 2,777 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| fov-move-w8 | 73.9% | 78.9% | 81.4% | 83.0% | 84.1% | 85.0% | 85.0% | 85.2% | 85.2% |
| fov-static-w8 | 73.8% | 79.2% | 81.3% | 82.4% | 83.7% | 84.2% | 84.9% | 84.9% | 85.2% |
| fov-move-w5 | 70.2% | 76.5% | 78.7% | 79.7% | 81.0% | 81.7% | 82.3% | 82.4% | 82.5% |
| fov-static-w5 | 70.5% | 75.9% | 77.3% | 78.9% | 79.8% | 80.3% | 80.7% | 80.9% | 80.8% |
