# Benchmark: wiring-fashion vs basic networks (2026-11-03 14:25)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s8-long | SPARC-dev-8 trained 3x longer (9 epochs) with a cooling learning rate | **88.3%** ± 0.4 | 88.1% / 88.3% / 88.9% / 88.0% / 88.1% | 0.332 | 96,306 | 97,923 | 0.130 | 0.92 | 902 |
| s8-grow | SPARC-dev-8 growing connections 4x as readily (growth 0.6 instead of 0.15) | **86.9%** ± 0.4 | 86.4% / 87.0% / 86.8% / 86.9% / 87.5% | 0.369 | 96,437 | 98,519 | 0.157 | 0.90 | 882 |
| s8-d50 | SPARC-dev-8 starting with 50% of the possible connections instead of 20% | **86.6%** ± 0.4 | 87.2% / 86.0% / 86.8% / 86.6% / 86.5% | 0.368 | 97,529 | 101,082 | 0.214 | 0.89 | 857 |
| s8-nofall | SPARC-dev-8 without the distance falloff (a connection's full weight gets through, however long) | **86.6%** ± 0.5 | 86.2% / 86.2% / 87.0% / 86.2% / 87.4% | 0.379 | 96,280 | 97,517 | 0.145 | 0.90 | 888 |
| s8-nosettle | SPARC-dev-8 without the critical period (rewiring and movement never fade) | **86.6%** ± 0.1 | 86.6% / 86.6% / 86.7% / 86.5% / 86.7% | 0.373 | 96,308 | 98,022 | 0.151 | 0.90 | 883 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **86.6%** ± 0.4 | 86.0% / 87.1% / 86.8% / 86.4% / 86.8% | 0.374 | 96,283 | 97,920 | 0.152 | 0.90 | 884 |
| s8-d100 | SPARC-dev-8 starting with every possible connection between layers | **86.4%** ± 0.8 | 86.8% / 85.4% / 86.9% / 85.7% / 87.1% | 0.373 | 99,952 | 106,937 | 0.323 | 0.86 | 807 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| s8-long | 83.7% | 86.1% | 86.7% |
| s8-grow | 83.7% | 86.2% | 86.9% |
| s8-d50 | 83.7% | 85.9% | 86.6% |
| s8-nofall | 84.6% | 86.1% | 86.6% |
| s8-nosettle | 83.9% | 86.1% | 86.6% |
| sparc-8 | 83.7% | 86.4% | 86.6% |
| s8-d100 | 83.6% | 85.5% | 86.4% |
