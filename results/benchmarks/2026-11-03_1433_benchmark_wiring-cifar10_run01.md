# Benchmark: wiring-cifar10 vs basic networks (2026-11-03 14:33)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s8-long | SPARC-dev-8 trained 3x longer (9 epochs) with a cooling learning rate | **38.6%** ± 1.1 | 39.4% / 39.8% / 38.5% / 37.0% / 38.5% | 1.738 | 96,303 | 97,345 | 0.127 | 0.40 | 397 |
| s8-nofall | SPARC-dev-8 without the distance falloff (a connection's full weight gets through, however long) | **36.8%** ± 0.7 | 37.7% / 37.0% / 36.4% / 35.9% / 37.1% | 1.793 | 96,283 | 97,089 | 0.143 | 0.38 | 379 |
| s8-d100 | SPARC-dev-8 starting with every possible connection between layers | **36.4%** ± 0.6 | 37.1% / 35.9% / 36.9% / 35.9% / 36.3% | 1.783 | 99,969 | 104,827 | 0.331 | 0.36 | 348 |
| s8-d50 | SPARC-dev-8 starting with 50% of the possible connections instead of 20% | **36.4%** ± 1.1 | 37.8% / 34.8% / 37.1% / 36.4% / 35.7% | 1.778 | 97,539 | 99,924 | 0.216 | 0.37 | 364 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **35.9%** ± 0.9 | 36.9% / 35.2% / 36.4% / 34.8% / 36.4% | 1.822 | 96,287 | 97,441 | 0.153 | 0.37 | 369 |
| s8-nosettle | SPARC-dev-8 without the critical period (rewiring and movement never fade) | **35.9%** ± 0.7 | 36.6% / 35.5% / 36.0% / 34.9% / 36.4% | 1.812 | 96,304 | 97,508 | 0.149 | 0.37 | 368 |
| s8-grow | SPARC-dev-8 growing connections 4x as readily (growth 0.6 instead of 0.15) | **35.6%** ± 1.1 | 37.2% / 35.2% / 35.0% / 34.4% / 36.2% | 1.817 | 96,434 | 97,855 | 0.157 | 0.37 | 364 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| s8-long | 30.9% | 34.4% | 35.9% |
| s8-nofall | 32.5% | 34.9% | 36.8% |
| s8-d100 | 30.6% | 33.9% | 36.4% |
| s8-d50 | 31.3% | 33.9% | 36.4% |
| sparc-8 | 30.9% | 34.5% | 35.9% |
| s8-nosettle | 30.1% | 34.3% | 35.9% |
| s8-grow | 31.1% | 34.7% | 35.6% |
