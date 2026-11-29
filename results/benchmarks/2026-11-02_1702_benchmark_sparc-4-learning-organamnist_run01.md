# Benchmark: SPARC-4 learning organamnist vs basic networks (2026-11-02 17:02)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| l4-long | SPARC-4 trained 3x longer (9 epochs) with a cooling learning rate | **92.4%** ± 0.7 | 92.2% / 91.8% / 93.2% | 0.260 | 96,326 | 100,994 | 0.541 | 0.96 | 915 |
| l4-cos | SPARC-4 with a cooling learning rate (cosine to zero by the last step) | **87.8%** ± 0.1 | 87.7% / 87.8% / 87.8% | 0.383 | 96,319 | 100,144 | 0.603 | 0.91 | 877 |
| l4-slope5 | SPARC-4 with a softer surrogate gradient (slope 5 instead of 25) | **86.5%** ± 0.5 | 86.6% / 87.0% / 86.0% | 0.420 | 96,322 | 101,306 | 0.473 | 0.90 | 854 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **83.9%** ± 1.0 | 84.8% / 82.8% / 84.0% | 0.480 | 96,319 | 101,182 | 0.568 | 0.87 | 829 |
| l4-act0 | SPARC-4 without the keep-neurons-alive rule | **83.8%** ± 0.6 | 84.4% / 83.7% / 83.2% | 0.477 | 96,319 | 101,122 | 0.432 | 0.87 | 828 |
| l4-scale15 | SPARC-4 with a stronger answer readout (score = charge x 15 instead of 5) | **82.7%** ± 0.7 | 82.8% / 83.2% / 82.0% | 0.549 | 96,325 | 100,961 | 0.464 | 0.86 | 819 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| l4-long | 79.7% | 83.8% | 85.5% |
| l4-cos | 80.7% | 86.6% | 87.8% |
| l4-slope5 | 80.6% | 85.0% | 86.5% |
| sparc-4 | 79.5% | 81.6% | 83.9% |
| l4-act0 | 79.1% | 81.5% | 83.8% |
| l4-scale15 | 77.7% | 81.8% | 82.7% |
