# Benchmark: ticks-timing vs basic networks (2026-11-03 15:55)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| sparc-9 | SPARC-dev-9: SPARC-dev-8 with light-speed distance (no falloff), 50% starting connections, 9 epochs, cooling rate | **97.2%** ± 0.0 | 97.2% | 0.110 | 97,577 | 98,759 | 0.045 | 1.00 | 984 |
| s9-w25 | SPARC-dev-9 looking at each image for 25 ms instead of 30 | **96.9%** ± 0.0 | 96.9% | 0.106 | 97,577 | 98,213 | 0.042 | 0.99 | 986 |
| s9-w20 | SPARC-dev-9 looking at each image for 20 ms instead of 30 (a third less simulation) | **96.8%** ± 0.0 | 96.8% | 0.105 | 97,581 | 97,727 | 0.040 | 0.99 | 991 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| sparc-9 | 94.7% | 95.4% | 96.4% | 96.7% | 96.7% | 97.0% | 97.0% | 97.0% | 97.2% |
| s9-w25 | 94.8% | 95.5% | 96.0% | 96.6% | 96.2% | 96.8% | 96.9% | 97.0% | 96.9% |
| s9-w20 | 94.2% | 95.4% | 96.0% | 96.9% | 96.9% | 96.7% | 96.9% | 96.9% | 96.8% |
