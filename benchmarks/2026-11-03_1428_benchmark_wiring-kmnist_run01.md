# Benchmark: wiring-kmnist vs basic networks (2026-11-03 14:28)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s8-long | SPARC-dev-8 trained 3x longer (9 epochs) with a cooling learning rate | **92.8%** ± 0.6 | 93.6% / 92.1% / 92.5% / 92.7% / 93.2% | 0.256 | 96,283 | 97,709 | 0.126 | 0.96 | 950 |
| s8-d100 | SPARC-dev-8 starting with every possible connection between layers | **92.0%** ± 0.7 | 91.5% / 91.8% / 91.6% / 91.6% / 93.2% | 0.274 | 99,973 | 106,447 | 0.328 | 0.92 | 864 |
| s8-nofall | SPARC-dev-8 without the distance falloff (a connection's full weight gets through, however long) | **91.8%** ± 0.4 | 92.0% / 91.8% / 92.2% / 91.8% / 91.2% | 0.281 | 96,282 | 97,404 | 0.143 | 0.95 | 943 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **91.8%** ± 0.7 | 92.0% / 91.1% / 91.6% / 91.3% / 92.8% | 0.288 | 96,281 | 97,763 | 0.156 | 0.95 | 939 |
| s8-d50 | SPARC-dev-8 starting with 50% of the possible connections instead of 20% | **91.6%** ± 0.2 | 91.5% / 91.6% / 91.8% / 91.8% / 91.3% | 0.282 | 97,536 | 100,770 | 0.216 | 0.94 | 909 |
| s8-nosettle | SPARC-dev-8 without the critical period (rewiring and movement never fade) | **91.6%** ± 0.2 | 91.6% / 91.5% / 91.8% / 91.4% / 91.5% | 0.291 | 96,291 | 97,860 | 0.146 | 0.95 | 936 |
| s8-grow | SPARC-dev-8 growing connections 4x as readily (growth 0.6 instead of 0.15) | **91.3%** ± 0.6 | 91.5% / 91.0% / 91.3% / 90.5% / 92.2% | 0.296 | 96,404 | 98,243 | 0.152 | 0.95 | 930 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| s8-long | 88.3% | 90.5% | 91.3% |
| s8-d100 | 88.1% | 91.3% | 92.0% |
| s8-nofall | 89.3% | 91.2% | 91.8% |
| sparc-8 | 88.0% | 90.6% | 91.8% |
| s8-d50 | 88.8% | 90.9% | 91.6% |
| s8-nosettle | 88.0% | 90.7% | 91.6% |
| s8-grow | 88.2% | 90.6% | 91.3% |
