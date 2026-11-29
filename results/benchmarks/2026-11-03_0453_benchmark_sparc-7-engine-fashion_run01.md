# Benchmark: SPARC-7 engine fashion vs basic networks (2026-11-03 04:53)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| sparc-7 | SPARC-7: SPARC-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **86.6%** ± 0.6 | 86.8% / 86.4% / 87.0% / 85.7% / 87.1% | 0.365 | 96,277 | 97,571 | 0.094 | 0.90 | 887 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| sparc-7 | 84.4% | 86.3% | 86.6% |
