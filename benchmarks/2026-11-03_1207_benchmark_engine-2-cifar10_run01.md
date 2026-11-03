# Benchmark: engine-2-cifar10 vs basic networks (2026-11-03 12:07)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| sparc-8 | SPARC-8: SPARC-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **35.9%** ± 0.9 | 36.9% / 35.2% / 36.4% / 34.8% / 36.4% | 1.822 | 96,287 | 97,441 | 0.082 | 0.37 | 369 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| sparc-8 | 30.9% | 34.5% | 35.9% |
