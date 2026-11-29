# Benchmark: lw81-kmnist vs basic networks (2026-11-03 22:51)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-lw | 81 moving fields (dev-11 rules) with each neuron learning its own field width | **93.4%** ± 0.4 | 93.4% / 93.0% / 93.3% / 94.0% / 93.3% | 0.230 | 65,582 | 66,337 | 0.105 | 1.42 | 1,408 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-lw | 87.9% | 90.9% | 92.0% | 92.5% | 93.0% | 93.3% | 93.3% | 93.4% | 93.4% |
