# Benchmark: SPARC-7 speed organamnist vs basic networks (2026-11-03 05:18)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| sparc-7 | SPARC-7: SPARC-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **87.9%** ± 1.5 | 88.9% / 87.4% / 87.2% / 86.1% / 89.9% | 0.391 | 96,292 | 97,177 | 0.096 | 0.91 | 904 |
| s7-w20 | SPARC-7 looking at each image for 20 ms instead of 30 | **86.5%** ± 1.5 | 87.4% / 86.4% / 86.7% / 84.0% / 87.9% | 0.431 | 96,294 | 96,535 | 0.081 | 0.90 | 896 |
| s7-b256 | SPARC-7 learning from 256 images per step instead of 128 | **84.7%** ± 2.6 | 86.3% / 84.2% / 85.4% / 80.5% / 87.3% | 0.494 | 96,293 | 97,047 | 0.077 | 0.88 | 873 |
| s7-fast | SPARC-7 with both: 20 ms per image and 256 images per step | **83.1%** ± 2.2 | 84.2% / 82.5% / 83.5% / 79.8% / 85.7% | 0.551 | 96,293 | 96,474 | 0.061 | 0.86 | 862 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| sparc-7 | 77.6% | 84.8% | 87.9% |
| s7-w20 | 76.1% | 83.1% | 86.5% |
| s7-b256 | 68.8% | 80.7% | 84.7% |
| s7-fast | 63.9% | 78.4% | 83.1% |
