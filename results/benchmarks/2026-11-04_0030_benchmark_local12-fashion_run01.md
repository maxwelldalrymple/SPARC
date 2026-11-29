# Benchmark: local12-fashion vs basic networks (2026-11-04 00:30)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s12-local | dev-12 with local learning (no backpropagation: sender x receiver need, growth-factor field, bias homeostasis, NMDA-like gate, sliding baseline) and shortcut connections from layer 1 to the answers | **79.8%** ± 0.3 | 79.5% / 79.7% / 79.6% / 80.0% / 80.2% | 0.551 | 66,410 | 65,107 | 0.185 | 1.20 | 1,226 |
| s12-local-static | the same, frozen in place | **79.1%** ± 0.7 | 78.5% / 78.8% / 79.7% / 78.4% / 80.0% | 0.577 | 66,171 | 64,951 | 0.166 | 1.19 | 1,217 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s12-local | 76.3% | 78.0% | 78.4% | 79.2% | 79.6% | 79.5% | 79.7% | 80.2% | 79.8% |
| s12-local-static | 77.3% | 78.5% | 78.7% | 78.5% | 79.0% | 78.9% | 79.0% | 79.0% | 79.1% |
