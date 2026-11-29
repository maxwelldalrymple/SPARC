# Benchmark: engine-2-mnist vs basic networks (2026-11-03 12:05)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| sparc-8 | SPARC-8: SPARC-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **95.3%** ± 0.3 | 95.2% / 95.9% / 95.0% / 95.3% / 95.3% | 0.164 | 96,278 | 97,388 | 0.083 | 0.99 | 979 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| sparc-8 | 93.0% | 94.7% | 95.3% |
