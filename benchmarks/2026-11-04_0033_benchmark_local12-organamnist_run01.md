# Benchmark: local12-organamnist vs basic networks (2026-11-04 00:33)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s12-local | dev-12 with local learning (no backpropagation: sender x receiver need, growth-factor field, bias homeostasis, NMDA-like gate, sliding baseline) and shortcut connections from layer 1 to the answers | **64.7%** ± 1.0 | 66.1% / 64.0% / 64.3% / 63.7% / 65.1% | 1.051 | 66,501 | 65,129 | 0.153 | 0.97 | 993 |
| s12-local-static | the same, frozen in place | **58.3%** ± 2.3 | 56.3% / 57.8% / 56.6% / 62.0% / 58.7% | 1.291 | 66,268 | 64,997 | 0.156 | 0.88 | 896 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s12-local | 60.5% | 63.1% | 63.4% | 63.5% | 64.4% | 64.2% | 64.9% | 64.7% | 64.7% |
| s12-local-static | 57.5% | 58.2% | 58.3% | 58.1% | 58.3% | 58.1% | 58.4% | 58.2% | 58.3% |
