# Benchmark: lw81-fashion vs basic networks (2026-11-03 22:49)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-lw | 81 moving fields (dev-11 rules) with each neuron learning its own field width | **88.2%** ± 0.5 | 88.3% / 88.1% / 88.3% / 88.8% / 87.5% | 0.329 | 65,586 | 66,189 | 0.104 | 1.35 | 1,333 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-lw | 83.3% | 85.6% | 86.7% | 86.9% | 87.4% | 87.9% | 88.1% | 88.0% | 88.2% |
