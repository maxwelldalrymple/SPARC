# Benchmark: morefields-kmnist vs basic networks (2026-11-03 22:23)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-move | dev-11 with 81 first-layer fields (9x9), moving | **93.2%** ± 0.2 | 93.2% / 93.5% / 92.8% / 93.3% / 93.2% | 0.240 | 65,569 | 65,818 | 0.731 | 1.42 | 1,416 |
| f9-dense | dev-11 with 81 first-layer fields (9x9), each seeing every pixel (reference) | **93.2%** ± 0.1 | 93.2% / 93.2% / 93.0% / 93.2% / 93.3% | 0.253 | 65,397 | 67,047 | 0.742 | 1.42 | 1,390 |
| f9-static | dev-11 with 81 first-layer fields (9x9), frozen | **92.9%** ± 0.3 | 93.0% / 93.0% / 92.5% / 93.2% / 92.5% | 0.245 | 65,361 | 65,089 | 0.652 | 1.42 | 1,427 |
| f8-dense | dev-11 with 64 first-layer fields (8x8), each seeing every pixel (reference) | **92.6%** ± 0.2 | 92.7% / 92.8% / 92.6% / 92.7% / 92.2% | 0.280 | 51,719 | 53,056 | 0.728 | 1.79 | 1,745 |
| f8-move | dev-11 with 64 first-layer fields (8x8), moving | **92.5%** ± 0.4 | 92.7% / 93.0% / 92.7% / 92.3% / 91.8% | 0.262 | 51,849 | 52,213 | 0.768 | 1.78 | 1,772 |
| f8-static | dev-11 with 64 first-layer fields (8x8), frozen | **91.6%** ± 0.5 | 91.4% / 92.3% / 91.8% / 91.6% / 91.0% | 0.286 | 51,685 | 51,620 | 0.664 | 1.77 | 1,775 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-move | 87.2% | 90.5% | 91.2% | 91.9% | 92.5% | 93.0% | 93.1% | 93.1% | 93.2% |
| f9-dense | 89.4% | 91.2% | 91.8% | 92.5% | 92.9% | 93.0% | 93.2% | 93.3% | 93.2% |
| f9-static | 87.4% | 90.2% | 91.2% | 91.9% | 92.5% | 92.7% | 92.9% | 92.8% | 92.9% |
| f8-dense | 88.4% | 90.4% | 91.2% | 91.8% | 92.4% | 92.3% | 92.6% | 92.5% | 92.6% |
| f8-move | 86.4% | 88.8% | 90.5% | 91.3% | 91.7% | 92.3% | 92.3% | 92.3% | 92.5% |
| f8-static | 85.9% | 88.6% | 90.2% | 90.9% | 91.4% | 91.4% | 91.5% | 91.6% | 91.6% |
