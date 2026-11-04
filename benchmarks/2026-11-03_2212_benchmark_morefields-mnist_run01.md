# Benchmark: morefields-mnist vs basic networks (2026-11-03 22:12)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-move | dev-11 with 81 first-layer fields (9x9), moving | **97.1%** ± 0.4 | 97.3% / 97.2% / 97.0% / 97.4% / 96.5% | 0.105 | 65,610 | 65,954 | 0.853 | 1.48 | 1,472 |
| f9-dense | dev-11 with 81 first-layer fields (9x9), each seeing every pixel (reference) | **96.7%** ± 0.4 | 97.1% / 96.9% / 96.8% / 96.0% / 96.6% | 0.125 | 65,393 | 66,406 | 0.739 | 1.48 | 1,456 |
| f8-move | dev-11 with 64 first-layer fields (8x8), moving | **96.6%** ± 0.4 | 96.9% / 96.3% / 97.3% / 96.5% / 96.2% | 0.120 | 51,872 | 52,275 | 0.851 | 1.86 | 1,848 |
| f9-static | dev-11 with 81 first-layer fields (9x9), frozen | **96.6%** ± 0.3 | 96.7% / 96.5% / 97.1% / 96.3% / 96.5% | 0.118 | 65,361 | 64,979 | 0.756 | 1.48 | 1,487 |
| f8-static | dev-11 with 64 first-layer fields (8x8), frozen | **96.5%** ± 0.2 | 96.5% / 96.5% / 96.8% / 96.5% / 96.3% | 0.130 | 51,685 | 51,441 | 0.778 | 1.87 | 1,876 |
| f8-dense | dev-11 with 64 first-layer fields (8x8), each seeing every pixel (reference) | **96.2%** ± 0.3 | 96.2% / 96.6% / 96.2% / 96.2% / 95.8% | 0.137 | 51,710 | 52,551 | 0.707 | 1.86 | 1,831 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-move | 93.8% | 95.1% | 96.0% | 96.2% | 96.5% | 97.0% | 97.0% | 97.1% | 97.1% |
| f9-dense | 94.0% | 95.3% | 95.9% | 96.0% | 96.5% | 96.7% | 96.8% | 96.7% | 96.7% |
| f8-move | 92.8% | 94.5% | 95.2% | 95.8% | 96.0% | 96.2% | 96.5% | 96.6% | 96.6% |
| f9-static | 93.8% | 95.2% | 95.9% | 96.0% | 96.4% | 96.5% | 96.7% | 96.7% | 96.6% |
| f8-static | 92.8% | 94.6% | 95.3% | 95.6% | 96.0% | 96.3% | 96.4% | 96.4% | 96.5% |
| f8-dense | 93.5% | 94.9% | 95.3% | 95.7% | 96.0% | 96.2% | 96.2% | 96.2% | 96.2% |
