# Benchmark: wiring-organamnist vs basic networks (2026-11-03 14:30)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s8-long | SPARC-dev-8 trained 3x longer (9 epochs) with a cooling learning rate | **92.2%** ± 1.3 | 92.5% / 92.3% / 92.4% / 90.0% / 93.5% | 0.267 | 96,328 | 97,526 | 0.130 | 0.96 | 945 |
| s8-d50 | SPARC-dev-8 starting with 50% of the possible connections instead of 20% | **88.7%** ± 1.6 | 89.6% / 86.6% / 88.7% / 88.0% / 90.6% | 0.366 | 97,575 | 100,132 | 0.214 | 0.91 | 886 |
| s8-nofall | SPARC-dev-8 without the distance falloff (a connection's full weight gets through, however long) | **88.2%** ± 1.9 | 88.5% / 87.6% / 90.0% / 85.3% / 89.5% | 0.363 | 96,315 | 97,290 | 0.161 | 0.92 | 907 |
| s8-d100 | SPARC-dev-8 starting with every possible connection between layers | **88.1%** ± 1.2 | 89.3% / 87.1% / 86.7% / 88.4% / 89.1% | 0.373 | 100,040 | 105,295 | 0.347 | 0.88 | 837 |
| sparc-8 | SPARC-dev-8: SPARC-dev-7 learning from 256 images per step at learning rate 0.006 (1.3x faster) | **87.3%** ± 0.9 | 87.8% / 87.3% / 87.0% / 86.1% / 88.4% | 0.407 | 96,314 | 97,549 | 0.149 | 0.91 | 895 |
| s8-nosettle | SPARC-dev-8 without the critical period (rewiring and movement never fade) | **87.3%** ± 1.5 | 88.2% / 87.9% / 85.8% / 85.5% / 88.9% | 0.403 | 96,326 | 97,653 | 0.156 | 0.91 | 894 |
| s8-grow | SPARC-dev-8 growing connections 4x as readily (growth 0.6 instead of 0.15) | **87.2%** ± 1.4 | 88.4% / 86.7% / 87.1% / 85.1% / 88.6% | 0.406 | 96,456 | 98,051 | 0.161 | 0.90 | 889 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| s8-long | 77.0% | 84.2% | 87.2% |
| s8-d50 | 77.5% | 85.6% | 88.7% |
| s8-nofall | 79.9% | 86.4% | 88.2% |
| s8-d100 | 75.6% | 84.6% | 88.1% |
| sparc-8 | 77.0% | 84.2% | 87.3% |
| s8-nosettle | 76.7% | 84.6% | 87.3% |
| s8-grow | 76.7% | 84.3% | 87.2% |
