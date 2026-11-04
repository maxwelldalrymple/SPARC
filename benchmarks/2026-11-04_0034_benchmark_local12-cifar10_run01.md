# Benchmark: local12-cifar10 vs basic networks (2026-11-04 00:34)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s12-local | dev-12 with local learning (no backpropagation: sender x receiver need, growth-factor field, bias homeostasis, NMDA-like gate, sliding baseline) and shortcut connections from layer 1 to the answers | **28.4%** ± 0.4 | 28.3% / 28.1% / 28.2% / 29.1% / 28.2% | 2.017 | 66,389 | 65,084 | 0.180 | 0.43 | 436 |
| s12-local-static | the same, frozen in place | **23.6%** ± 1.1 | 24.7% / 22.2% / 24.6% / 24.1% / 22.8% | 2.208 | 66,171 | 64,945 | 0.175 | 0.36 | 364 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s12-local | 26.4% | 27.6% | 27.7% | 28.4% | 28.2% | 28.5% | 28.4% | 28.5% | 28.4% |
| s12-local-static | 25.3% | 24.3% | 24.1% | 24.2% | 23.9% | 23.5% | 23.9% | 23.6% | 23.6% |
