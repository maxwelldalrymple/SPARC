# Benchmark: SPARC-6 speed mnist vs basic networks (2026-11-03 02:22)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **96.3%** ± 0.3 | 96.5% / 96.6% / 96.0% / 95.9% / 96.5% | 0.119 | 99,747 | 99,580 | 0.010 | 0.97 | 967 |
| s6-w30 | SPARC-6 looking at each image for 30 ms instead of 60 (half the simulated time: faster) | **95.8%** ± 0.2 | 95.9% / 95.6% / 96.0% / 95.6% / 95.9% | 0.144 | 96,268 | 97,205 | 0.289 | 0.99 | 985 |
| sparc-6 | SPARC-6: SPARC-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **95.7%** ± 0.7 | 95.8% / 95.2% / 94.9% / 95.9% / 96.6% | 0.152 | 96,268 | 98,823 | 0.491 | 0.99 | 968 |
| s6-fast | SPARC-6 with both: 128 images per step and 30 ms per image | **95.4%** ± 0.4 | 95.5% / 95.2% / 95.2% / 95.2% / 96.1% | 0.157 | 96,269 | 97,072 | 0.186 | 0.99 | 983 |
| s6-b128 | SPARC-6 learning from 128 images per step instead of 64 (fewer, bigger steps: faster) | **95.4%** ± 0.4 | 95.6% / 95.0% / 95.1% / 95.2% / 95.9% | 0.168 | 96,268 | 98,430 | 0.321 | 0.99 | 969 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| mlp-w2 | 94.7% | 95.8% | 96.3% |
| s6-w30 | 94.2% | 95.3% | 95.8% |
| sparc-6 | 94.3% | 95.3% | 95.7% |
| s6-fast | 93.2% | 94.9% | 95.4% |
| s6-b128 | 93.5% | 94.9% | 95.4% |
