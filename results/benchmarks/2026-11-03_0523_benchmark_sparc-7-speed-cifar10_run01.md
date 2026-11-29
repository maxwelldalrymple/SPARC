# Benchmark: SPARC-7 speed cifar10 vs basic networks (2026-11-03 05:23)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s7-w20 | SPARC-7 looking at each image for 20 ms instead of 30 | **36.6%** ± 0.9 | 37.5% / 36.0% / 35.7% / 36.0% / 37.5% | 1.797 | 96,277 | 96,424 | 0.078 | 0.38 | 379 |
| sparc-7 | SPARC-7: SPARC-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **36.5%** ± 0.4 | 36.8% / 36.4% / 36.6% / 35.8% / 36.6% | 1.797 | 96,277 | 97,074 | 0.094 | 0.38 | 376 |
| s7-b256 | SPARC-7 learning from 256 images per step instead of 128 | **35.2%** ± 0.8 | 36.4% / 34.9% / 35.9% / 34.3% / 34.8% | 1.823 | 96,276 | 96,971 | 0.074 | 0.37 | 363 |
| s7-fast | SPARC-7 with both: 20 ms per image and 256 images per step | **35.0%** ± 1.4 | 35.9% / 34.1% / 35.8% / 33.1% / 36.3% | 1.838 | 96,276 | 96,389 | 0.056 | 0.36 | 363 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| s7-w20 | 30.0% | 35.1% | 36.6% |
| sparc-7 | 31.5% | 34.1% | 36.5% |
| s7-b256 | 29.1% | 34.3% | 35.2% |
| s7-fast | 26.5% | 32.0% | 35.0% |
