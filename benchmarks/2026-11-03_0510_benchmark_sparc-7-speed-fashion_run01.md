# Benchmark: SPARC-7 speed fashion vs basic networks (2026-11-03 05:10)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s7-w20 | SPARC-7 looking at each image for 20 ms instead of 30 | **86.8%** ± 0.4 | 86.9% / 86.6% / 87.0% / 86.3% / 87.4% | 0.370 | 96,282 | 96,883 | 0.081 | 0.90 | 896 |
| sparc-7 | SPARC-7: SPARC-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **86.6%** ± 0.6 | 86.8% / 86.4% / 87.0% / 85.7% / 87.1% | 0.365 | 96,277 | 97,571 | 0.096 | 0.90 | 887 |
| s7-b256 | SPARC-7 learning from 256 images per step instead of 128 | **86.4%** ± 0.7 | 86.2% / 87.2% / 85.8% / 85.9% / 87.1% | 0.378 | 96,277 | 97,429 | 0.075 | 0.90 | 887 |
| s7-fast | SPARC-7 with both: 20 ms per image and 256 images per step | **86.2%** ± 0.3 | 86.2% / 86.1% / 85.7% / 86.6% / 86.5% | 0.394 | 96,277 | 96,787 | 0.059 | 0.90 | 891 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| s7-w20 | 83.7% | 85.9% | 86.8% |
| sparc-7 | 84.4% | 86.3% | 86.6% |
| s7-b256 | 81.9% | 85.6% | 86.4% |
| s7-fast | 79.3% | 84.6% | 86.2% |
