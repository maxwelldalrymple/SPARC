# Benchmark: SPARC-7 rate kmnist vs basic networks (2026-11-03 05:38)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| sparc-7 | SPARC-7: SPARC-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **91.8%** ± 0.3 | 92.1% / 91.8% / 91.8% / 91.2% / 92.0% | 0.286 | 96,274 | 97,384 | 0.100 | 0.95 | 943 |
| s7-b256-lr6 | SPARC-7, batch 256, learning rate 0.006 (x2: scaled with the batch) | **91.5%** ± 0.8 | 91.5% / 90.6% / 92.5% / 91.0% / 92.0% | 0.295 | 96,282 | 97,754 | 0.077 | 0.95 | 936 |
| s7-w20 | SPARC-7 looking at each image for 20 ms instead of 30 | **91.4%** ± 0.4 | 91.3% / 91.0% / 91.1% / 91.9% / 91.8% | 0.296 | 96,274 | 96,726 | 0.079 | 0.95 | 945 |
| s7-fast-lr6 | SPARC-7, 20 ms + batch 256, learning rate 0.006 | **91.3%** ± 0.6 | 91.6% / 90.3% / 91.3% / 91.2% / 91.9% | 0.301 | 96,284 | 96,957 | 0.066 | 0.95 | 941 |
| s7-b256 | SPARC-7 learning from 256 images per step instead of 128 | **91.1%** ± 0.3 | 90.9% / 91.5% / 91.0% / 90.9% / 91.5% | 0.316 | 96,274 | 97,259 | 0.075 | 0.95 | 937 |
| s7-b256-lr42 | SPARC-7, batch 256, learning rate 0.0042 (x1.4: the usual rule for a doubled batch with Adam) | **91.1%** ± 0.4 | 91.0% / 90.5% / 91.0% / 91.3% / 91.7% | 0.300 | 96,277 | 97,474 | 0.078 | 0.95 | 935 |
| s7-fast-lr42 | SPARC-7, 20 ms + batch 256, learning rate 0.0042 | **91.0%** ± 0.5 | 91.0% / 90.4% / 91.0% / 90.8% / 91.7% | 0.317 | 96,279 | 96,781 | 0.065 | 0.94 | 940 |
| s7-fast | SPARC-7 with both: 20 ms per image and 256 images per step | **90.5%** ± 0.6 | 91.0% / 89.8% / 90.4% / 90.0% / 91.1% | 0.343 | 96,274 | 96,659 | 0.059 | 0.94 | 936 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| sparc-7 | 88.4% | 91.1% | 91.8% |
| s7-b256-lr6 | 88.2% | 90.8% | 91.5% |
| s7-w20 | 87.8% | 90.6% | 91.4% |
| s7-fast-lr6 | 87.0% | 90.0% | 91.3% |
| s7-b256 | 85.6% | 89.8% | 91.1% |
| s7-b256-lr42 | 87.1% | 90.3% | 91.1% |
| s7-fast-lr42 | 85.8% | 89.6% | 91.0% |
| s7-fast | 83.7% | 88.8% | 90.5% |
