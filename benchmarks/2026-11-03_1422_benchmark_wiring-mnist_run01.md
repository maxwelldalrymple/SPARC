# Benchmark: wiring-mnist vs basic networks (2026-11-03 14:22)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s8-long | SPARC-dev-8 trained 3x longer (9 epochs) with a cooling learning rate | **96.2%** ± 0.4 | 96.5% / 95.9% / 96.5% / 95.9% / 96.5% | 0.135 | 96,278 | 97,361 | 0.125 | 1.00 | 988 |
| s8-nofall | SPARC-dev-8 without the distance falloff (a connection's full weight gets through, however long) | **95.7%** ± 0.2 | 95.8% / 95.9% / 95.7% / 95.4% / 95.9% | 0.151 | 96,278 | 96,972 | 0.160 | 0.99 | 987 |
| s8-d100 | SPARC-dev-8 starting with every possible connection between layers | **95.7%** ± 0.3 | 95.7% / 95.7% / 95.9% / 95.3% / 96.1% | 0.149 | 99,951 | 104,529 | 0.352 | 0.96 | 916 |
| s8-grow | SPARC-dev-8 growing connections 4x as readily (growth 0.6 instead of 0.15) | **95.6%** ± 0.2 | 95.5% / 95.4% / 95.7% / 95.7% / 95.9% | 0.158 | 96,374 | 97,810 | 0.163 | 0.99 | 978 |
| s8-d50 | SPARC-dev-8 starting with 50% of the possible connections instead of 20% | **95.5%** ± 0.3 | 95.5% / 95.5% / 96.0% / 95.2% / 95.5% | 0.156 | 97,527 | 99,983 | 0.228 | 0.98 | 955 |
| s8-nosettle | SPARC-dev-8 without the critical period (rewiring and movement never fade) | **95.3%** ± 0.2 | 95.4% / 95.5% / 95.1% / 95.2% / 95.5% | 0.165 | 96,277 | 97,497 | 0.151 | 0.99 | 978 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **95.3%** ± 0.3 | 95.2% / 95.9% / 95.0% / 95.3% / 95.3% | 0.164 | 96,278 | 97,388 | 0.164 | 0.99 | 979 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| s8-long | 93.0% | 94.8% | 95.3% |
| s8-nofall | 94.0% | 95.0% | 95.7% |
| s8-d100 | 93.4% | 95.0% | 95.7% |
| s8-grow | 92.9% | 94.7% | 95.6% |
| s8-d50 | 93.7% | 94.8% | 95.5% |
| s8-nosettle | 92.9% | 94.5% | 95.3% |
| sparc-8 | 93.0% | 94.7% | 95.3% |
