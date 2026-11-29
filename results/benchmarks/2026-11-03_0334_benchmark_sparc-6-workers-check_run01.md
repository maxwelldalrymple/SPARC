# Benchmark: SPARC-6 workers check vs basic networks (2026-11-03 03:34)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| sparc-6 | SPARC-6: SPARC-5 with weaker signals (x0.4), so the first layer no longer fires near flat out | **95.4%** ± 0.5 | 95.8% / 95.2% / 94.9% / 95.9% | 0.155 | 96,268 | 98,819 | 0.455 | 0.99 | 966 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| sparc-6 | 94.2% | 95.1% | 95.4% |
