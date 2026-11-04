# Benchmark: morefields-cifar10 vs basic networks (2026-11-03 22:34)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-static | dev-11 with 81 first-layer fields (9x9), frozen | **40.9%** ± 1.1 | 41.1% / 40.3% / 40.8% / 42.6% / 39.9% | 1.646 | 65,361 | 64,794 | 0.896 | 0.63 | 632 |
| f9-dense | dev-11 with 81 first-layer fields (9x9), each seeing every pixel (reference) | **40.9%** ± 0.7 | 41.7% / 40.8% / 41.3% / 40.9% / 39.8% | 1.668 | 65,401 | 66,162 | 0.936 | 0.63 | 618 |
| f9-move | dev-11 with 81 first-layer fields (9x9), moving | **40.7%** ± 0.3 | 40.6% / 41.1% / 40.8% / 40.5% / 40.3% | 1.657 | 65,578 | 65,230 | 0.970 | 0.62 | 623 |
| f8-dense | dev-11 with 64 first-layer fields (8x8), each seeing every pixel (reference) | **39.5%** ± 0.8 | 38.9% / 39.9% / 40.7% / 38.6% / 39.1% | 1.713 | 51,720 | 52,382 | 0.910 | 0.76 | 753 |
| f8-move | dev-11 with 64 first-layer fields (8x8), moving | **39.2%** ± 0.6 | 38.3% / 39.8% / 39.0% / 39.8% / 39.4% | 1.693 | 51,834 | 51,650 | 0.959 | 0.76 | 760 |
| f8-static | dev-11 with 64 first-layer fields (8x8), frozen | **38.5%** ± 1.5 | 39.7% / 38.6% / 40.2% / 36.9% / 37.0% | 1.698 | 51,685 | 51,307 | 0.864 | 0.74 | 750 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-static | 32.9% | 36.6% | 38.8% | 39.8% | 39.5% | 40.0% | 40.8% | 40.9% | 40.9% |
| f9-dense | 33.5% | 35.2% | 37.4% | 38.2% | 39.2% | 40.3% | 40.1% | 40.8% | 40.9% |
| f9-move | 31.9% | 35.2% | 37.6% | 38.4% | 39.0% | 39.9% | 40.2% | 40.5% | 40.7% |
| f8-dense | 32.1% | 34.1% | 36.3% | 37.3% | 37.4% | 38.6% | 38.9% | 39.3% | 39.5% |
| f8-move | 31.3% | 34.3% | 36.2% | 36.4% | 37.4% | 38.6% | 39.0% | 39.1% | 39.2% |
| f8-static | 30.4% | 34.1% | 35.9% | 37.0% | 37.5% | 38.0% | 38.3% | 38.8% | 38.5% |
