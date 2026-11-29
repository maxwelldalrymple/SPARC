# Benchmark: morefields-organamnist vs basic networks (2026-11-03 22:29)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-dense | dev-11 with 81 first-layer fields (9x9), each seeing every pixel (reference) | **93.0%** ± 0.4 | 93.0% / 93.2% / 93.2% / 92.3% / 93.1% | 0.240 | 65,417 | 66,737 | 0.722 | 1.42 | 1,393 |
| f8-dense | dev-11 with 64 first-layer fields (8x8), each seeing every pixel (reference) | **91.8%** ± 0.5 | 92.2% / 91.2% / 92.3% / 92.0% / 91.3% | 0.270 | 51,737 | 52,680 | 0.702 | 1.77 | 1,742 |
| f9-move | dev-11 with 81 first-layer fields (9x9), moving | **88.8%** ± 1.0 | 90.0% / 88.7% / 89.0% / 89.1% / 87.4% | 0.350 | 65,564 | 65,674 | 0.677 | 1.36 | 1,353 |
| f9-static | dev-11 with 81 first-layer fields (9x9), frozen | **88.8%** ± 0.9 | 88.8% / 88.6% / 89.6% / 89.6% / 87.4% | 0.349 | 65,377 | 65,058 | 0.648 | 1.36 | 1,365 |
| f8-static | dev-11 with 64 first-layer fields (8x8), frozen | **86.5%** ± 1.0 | 85.3% / 86.2% / 87.9% / 86.2% / 86.6% | 0.404 | 51,702 | 51,473 | 0.587 | 1.67 | 1,680 |
| f8-move | dev-11 with 64 first-layer fields (8x8), moving | **86.0%** ± 1.1 | 85.2% / 86.0% / 87.9% / 85.7% / 85.2% | 0.411 | 51,830 | 51,894 | 0.665 | 1.66 | 1,657 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-dense | 80.8% | 86.5% | 88.8% | 90.1% | 91.6% | 92.2% | 92.8% | 92.8% | 93.0% |
| f8-dense | 79.4% | 85.3% | 87.3% | 89.1% | 90.4% | 91.0% | 91.6% | 91.7% | 91.8% |
| f9-move | 75.4% | 81.5% | 83.9% | 85.6% | 86.7% | 87.6% | 88.3% | 88.5% | 88.8% |
| f9-static | 75.9% | 81.5% | 84.0% | 85.6% | 86.7% | 87.8% | 88.5% | 88.6% | 88.8% |
| f8-static | 73.7% | 79.7% | 82.4% | 84.0% | 85.4% | 85.8% | 86.3% | 86.4% | 86.5% |
| f8-move | 73.2% | 79.5% | 82.1% | 83.6% | 85.3% | 85.6% | 85.9% | 86.1% | 86.0% |
