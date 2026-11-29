# Benchmark: SPARC-7 rate mnist vs basic networks (2026-11-03 05:30)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s7-fast-lr6 | SPARC-7, 20 ms + batch 256, learning rate 0.006 | **95.5%** ± 0.3 | 95.7% / 95.5% / 95.1% / 95.5% / 95.8% | 0.166 | 96,283 | 96,737 | 0.058 | 0.99 | 987 |
| s7-w20 | SPARC-7 looking at each image for 20 ms instead of 30 | **95.5%** ± 0.2 | 95.6% / 95.5% / 95.0% / 95.6% / 95.7% | 0.162 | 96,269 | 96,523 | 0.074 | 0.99 | 989 |
| sparc-7 | SPARC-7: SPARC-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **95.4%** ± 0.3 | 95.5% / 95.3% / 95.3% / 95.0% / 95.8% | 0.157 | 96,269 | 97,081 | 0.095 | 0.99 | 982 |
| s7-b256-lr6 | SPARC-7, batch 256, learning rate 0.006 (x2: scaled with the batch) | **95.3%** ± 0.3 | 95.1% / 95.7% / 95.1% / 95.2% / 95.7% | 0.164 | 96,278 | 97,382 | 0.074 | 0.99 | 979 |
| s7-b256-lr42 | SPARC-7, batch 256, learning rate 0.0042 (x1.4: the usual rule for a doubled batch with Adam) | **95.3%** ± 0.2 | 95.0% / 95.5% / 95.3% / 95.2% / 95.5% | 0.171 | 96,273 | 97,159 | 0.081 | 0.99 | 981 |
| s7-fast-lr42 | SPARC-7, 20 ms + batch 256, learning rate 0.0042 | **95.1%** ± 0.6 | 95.8% / 95.7% / 94.2% / 95.2% / 94.8% | 0.182 | 96,275 | 96,590 | 0.056 | 0.99 | 985 |
| s7-b256 | SPARC-7 learning from 256 images per step instead of 128 | **94.7%** ± 0.3 | 94.6% / 95.2% / 94.3% / 94.7% / 94.9% | 0.193 | 96,269 | 96,985 | 0.068 | 0.98 | 977 |
| s7-fast | SPARC-7 with both: 20 ms per image and 256 images per step | **94.7%** ± 0.3 | 94.2% / 94.8% / 94.6% / 94.6% / 95.0% | 0.211 | 96,268 | 96,490 | 0.054 | 0.98 | 981 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| s7-fast-lr6 | 92.4% | 94.7% | 95.5% |
| s7-w20 | 92.6% | 94.7% | 95.5% |
| sparc-7 | 93.3% | 94.8% | 95.4% |
| s7-b256-lr6 | 93.1% | 94.8% | 95.3% |
| s7-b256-lr42 | 92.5% | 94.5% | 95.3% |
| s7-fast-lr42 | 91.5% | 94.1% | 95.1% |
| s7-b256 | 91.2% | 93.8% | 94.7% |
| s7-fast | 89.5% | 93.5% | 94.7% |
