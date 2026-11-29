# Benchmark: local12-mnist vs basic networks (2026-11-04 00:29)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| s12-local | dev-12 with local learning (no backpropagation: sender x receiver need, growth-factor field, bias homeostasis, NMDA-like gate, sliding baseline) and shortcut connections from layer 1 to the answers | **85.8%** ± 0.7 | 86.2% / 84.9% / 86.7% / 85.5% / 85.5% | 0.470 | 66,457 | 65,119 | 0.151 | 1.29 | 1,317 |
| s12-local-static | the same, frozen in place | **84.4%** ± 0.7 | 83.9% / 84.7% / 85.0% / 85.0% / 83.6% | 0.522 | 66,171 | 64,954 | 0.166 | 1.28 | 1,300 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| s12-local | 80.7% | 82.9% | 84.5% | 85.1% | 85.1% | 85.6% | 85.7% | 85.7% | 85.8% |
| s12-local-static | 81.3% | 82.7% | 83.5% | 84.0% | 84.0% | 84.2% | 84.3% | 84.5% | 84.4% |
