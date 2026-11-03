# Benchmark: SPARC-7 speed timing vs basic networks (2026-11-03 05:27)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **96.6%** ± 0.0 | 96.5% / 96.6% | 0.109 | 99,747 | 99,580 | 0.012 | 0.97 | 970 |
| s7-w20 | SPARC-7 looking at each image for 20 ms instead of 30 | **95.6%** ± 0.0 | 95.6% / 95.5% | 0.157 | 96,298 | 96,558 | 0.077 | 0.99 | 990 |
| sparc-7 | SPARC-7: SPARC-6 learning from 128 images per step and looking at each for 30 ms (2.6x faster) | **95.4%** ± 0.2 | 95.5% / 95.3% | 0.154 | 96,298 | 97,128 | 0.094 | 0.99 | 982 |
| s7-b256 | SPARC-7 learning from 256 images per step instead of 128 | **94.9%** ± 0.4 | 94.6% / 95.2% | 0.189 | 96,300 | 97,019 | 0.071 | 0.99 | 978 |
| s7-fast | SPARC-7 with both: 20 ms per image and 256 images per step | **94.5%** ± 0.4 | 94.2% / 94.8% | 0.215 | 96,298 | 96,510 | 0.056 | 0.98 | 980 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 94.6% | 95.9% | 96.6% |
| s7-w20 | 92.9% | 94.7% | 95.6% |
| sparc-7 | 93.5% | 94.5% | 95.4% |
| s7-b256 | 91.2% | 93.8% | 94.9% |
| s7-fast | 89.7% | 93.2% | 94.5% |
