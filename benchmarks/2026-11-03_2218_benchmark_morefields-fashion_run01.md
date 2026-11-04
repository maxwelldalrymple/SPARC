# Benchmark: morefields-fashion vs basic networks (2026-11-03 22:18)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-dense | dev-11 with 81 first-layer fields (9x9), each seeing every pixel (reference) | **88.6%** ± 0.3 | 88.1% / 88.5% / 88.7% / 88.9% / 88.6% | 0.330 | 65,397 | 66,919 | 0.762 | 1.35 | 1,324 |
| f9-move | dev-11 with 81 first-layer fields (9x9), moving | **87.9%** ± 0.5 | 88.1% / 88.1% / 87.6% / 88.5% / 87.4% | 0.334 | 65,586 | 65,887 | 0.746 | 1.34 | 1,335 |
| f8-dense | dev-11 with 64 first-layer fields (8x8), each seeing every pixel (reference) | **87.9%** ± 0.3 | 88.2% / 87.9% / 87.7% / 87.5% / 88.2% | 0.337 | 51,720 | 53,029 | 0.698 | 1.70 | 1,658 |
| f9-static | dev-11 with 81 first-layer fields (9x9), frozen | **87.8%** ± 0.6 | 87.8% / 87.2% / 88.8% / 88.0% / 87.4% | 0.336 | 65,361 | 65,093 | 0.746 | 1.34 | 1,349 |
| f8-static | dev-11 with 64 first-layer fields (8x8), frozen | **87.6%** ± 0.4 | 87.5% / 87.2% / 87.4% / 88.2% / 87.5% | 0.348 | 51,685 | 51,618 | 0.671 | 1.69 | 1,697 |
| f8-move | dev-11 with 64 first-layer fields (8x8), moving | **87.5%** ± 0.4 | 86.9% / 87.8% / 87.4% / 88.0% / 87.3% | 0.343 | 51,843 | 52,281 | 0.791 | 1.69 | 1,673 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-dense | 84.4% | 86.2% | 86.9% | 87.2% | 87.9% | 88.3% | 88.4% | 88.4% | 88.6% |
| f9-move | 83.0% | 84.9% | 85.7% | 86.9% | 87.3% | 87.6% | 87.6% | 87.9% | 87.9% |
| f8-dense | 84.3% | 85.7% | 86.2% | 87.0% | 87.2% | 87.5% | 87.9% | 88.0% | 87.9% |
| f9-static | 83.0% | 85.4% | 86.1% | 86.7% | 87.6% | 87.6% | 87.9% | 87.9% | 87.8% |
| f8-static | 82.6% | 84.5% | 85.8% | 86.6% | 86.9% | 87.3% | 87.4% | 87.5% | 87.6% |
| f8-move | 83.0% | 84.9% | 86.0% | 86.2% | 86.8% | 86.9% | 87.2% | 87.4% | 87.5% |
