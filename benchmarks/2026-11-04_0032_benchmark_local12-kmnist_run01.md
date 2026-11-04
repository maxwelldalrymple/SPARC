# Benchmark: local12-kmnist vs basic networks (2026-11-04 00:32)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s12-local | dev-12 with local learning (no backpropagation: sender x receiver need, growth-factor field, bias homeostasis, NMDA-like gate, sliding baseline) and shortcut connections from layer 1 to the answers | **74.7%** ± 0.6 | 74.0% / 75.0% / 75.5% / 74.6% / 74.2% | 0.796 | 66,418 | 65,107 | 0.154 | 1.12 | 1,147 |
| s12-local-static | the same, frozen in place | **69.2%** ± 0.7 | 69.2% / 68.8% / 68.3% / 70.2% / 69.3% | 0.956 | 66,171 | 64,949 | 0.155 | 1.05 | 1,065 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s12-local | 68.2% | 71.0% | 72.6% | 73.9% | 74.2% | 74.6% | 74.8% | 74.6% | 74.7% |
| s12-local-static | 67.8% | 68.5% | 69.3% | 69.3% | 69.1% | 69.3% | 69.0% | 69.2% | 69.2% |
