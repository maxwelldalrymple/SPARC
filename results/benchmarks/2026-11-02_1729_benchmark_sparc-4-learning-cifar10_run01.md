# Benchmark: SPARC-4 learning cifar10 vs basic networks (2026-11-02 17:29)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| l4-long | SPARC-4 trained 3x longer (9 epochs) with a cooling learning rate | **37.3%** ± 0.2 | 37.4% / 37.1% / 37.5% | 1.779 | 96,314 | 101,154 | 0.486 | 0.39 | 369 |
| l4-cos | SPARC-4 with a cooling learning rate (cosine to zero by the last step) | **35.4%** ± 0.3 | 35.3% / 35.8% / 35.1% | 1.844 | 96,310 | 100,583 | 0.495 | 0.37 | 352 |
| l4-act0 | SPARC-4 without the keep-neurons-alive rule | **32.6%** ± 1.4 | 31.2% / 32.6% / 34.1% | 1.912 | 96,313 | 101,297 | 0.452 | 0.34 | 322 |
| l4-slope5 | SPARC-4 with a softer surrogate gradient (slope 5 instead of 25) | **31.9%** ± 1.6 | 32.1% / 30.2% / 33.5% | 1.920 | 96,312 | 101,383 | 0.462 | 0.33 | 315 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **31.7%** ± 1.9 | 29.9% / 33.7% / 31.5% | 1.921 | 96,311 | 101,495 | 0.474 | 0.33 | 312 |
| l4-scale15 | SPARC-4 with a stronger answer readout (score = charge x 15 instead of 5) | **27.6%** ± 1.9 | 25.4% / 29.1% / 28.1% | 2.073 | 96,315 | 101,534 | 0.469 | 0.29 | 271 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| l4-long | 30.4% | 32.1% | 32.4% |
| l4-cos | 31.1% | 34.7% | 35.4% |
| l4-act0 | 29.9% | 31.1% | 32.6% |
| l4-slope5 | 30.3% | 29.9% | 31.9% |
| sparc-4 | 31.4% | 32.1% | 31.7% |
| l4-scale15 | 24.4% | 30.0% | 27.6% |
