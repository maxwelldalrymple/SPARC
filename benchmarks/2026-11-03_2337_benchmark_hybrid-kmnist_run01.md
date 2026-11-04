# Benchmark: hybrid-kmnist vs basic networks (2026-11-03 23:37)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 9 epochs, seeds 1, 2, 3, 4, 5. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| f9-hybrid-static | the same hybrid with every neuron frozen | **92.2%** ± 0.3 | 92.2% / 92.6% / 92.5% / 92.1% / 91.8% | 0.271 | 65,361 | 66,485 | 0.168 | 1.41 | 1,387 |
| f9-hybrid | f9-local with layer 1 -> 2 weights learning at a tenth of the normal rate (movement leads) | **92.2%** ± 0.4 | 91.5% / 92.2% / 92.3% / 92.0% / 92.7% | 0.266 | 65,640 | 67,177 | 0.181 | 1.40 | 1,372 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 |
|---|---|---|---|---|---|---|---|---|---|
| f9-hybrid-static | 85.9% | 89.2% | 90.4% | 91.1% | 91.7% | 91.9% | 92.1% | 92.1% | 92.2% |
| f9-hybrid | 85.6% | 89.3% | 90.7% | 91.6% | 91.9% | 92.0% | 92.3% | 92.2% | 92.2% |
