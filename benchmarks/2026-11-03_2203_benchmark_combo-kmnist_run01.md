# Benchmark: combo-kmnist vs basic networks (2026-11-03 22:03)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| fov-combo | dev-11 candidate: 36 moving fields 5 pixels wide that bounce off the image's edge | **90.3%** ± 0.9 | 89.2% / 91.5% / 90.8% / 90.5% / 89.5% | 0.328 | 29,259 | 29,470 | 0.061 | 3.09 | 3,064 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| fov-combo | 83.4% | 86.9% | 88.3% | 89.1% | 89.7% | 90.1% | 90.3% | 90.2% | 90.3% |
