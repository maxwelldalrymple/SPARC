# Benchmark: SPARC-7 rate organamnist vs basic networks (2026-11-03 05:42)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| sparc-7 | SPARC-7: SPARC-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **87.9%** ± 1.5 | 88.9% / 87.4% / 87.2% / 86.1% / 89.9% | 0.391 | 96,292 | 97,177 | 0.096 | 0.91 | 904 |
| s7-b256-lr6 | SPARC-7, batch 256, learning rate 0.006 (x2: scaled with the batch) | **87.2%** ± 1.6 | 88.0% / 86.9% / 86.5% / 85.4% / 89.5% | 0.403 | 96,318 | 97,549 | 0.083 | 0.91 | 894 |
| s7-fast-lr6 | SPARC-7, 20 ms + batch 256, learning rate 0.006 | **87.1%** ± 1.3 | 88.6% / 87.1% / 86.6% / 85.2% / 87.8% | 0.425 | 96,318 | 96,770 | 0.063 | 0.90 | 900 |
| s7-w20 | SPARC-7 looking at each image for 20 ms instead of 30 | **86.5%** ± 1.5 | 87.4% / 86.4% / 86.7% / 84.0% / 87.9% | 0.431 | 96,294 | 96,535 | 0.081 | 0.90 | 896 |
| s7-b256-lr42 | SPARC-7, batch 256, learning rate 0.0042 (x1.4: the usual rule for a doubled batch with Adam) | **86.4%** ± 1.6 | 87.1% / 85.4% / 86.6% / 84.5% / 88.6% | 0.442 | 96,299 | 97,244 | 0.082 | 0.90 | 889 |
| s7-fast-lr42 | SPARC-7, 20 ms + batch 256, learning rate 0.0042 | **85.2%** ± 1.8 | 86.6% / 85.0% / 84.9% / 82.6% / 87.1% | 0.475 | 96,298 | 96,585 | 0.057 | 0.89 | 882 |
| s7-b256 | SPARC-7 learning from 256 images per step instead of 128 | **84.7%** ± 2.6 | 86.3% / 84.2% / 85.4% / 80.5% / 87.3% | 0.494 | 96,293 | 97,047 | 0.077 | 0.88 | 873 |
| s7-fast | SPARC-7 with both: 20 ms per image and 256 images per step | **83.1%** ± 2.2 | 84.2% / 82.5% / 83.5% / 79.8% / 85.7% | 0.551 | 96,293 | 96,474 | 0.061 | 0.86 | 862 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| sparc-7 | 77.6% | 84.8% | 87.9% |
| s7-b256-lr6 | 76.6% | 84.4% | 87.2% |
| s7-fast-lr6 | 75.3% | 83.2% | 87.1% |
| s7-w20 | 76.1% | 83.1% | 86.5% |
| s7-b256-lr42 | 74.1% | 82.6% | 86.4% |
| s7-fast-lr42 | 70.2% | 81.1% | 85.2% |
| s7-b256 | 68.8% | 80.7% | 84.7% |
| s7-fast | 63.9% | 78.4% | 83.1% |
