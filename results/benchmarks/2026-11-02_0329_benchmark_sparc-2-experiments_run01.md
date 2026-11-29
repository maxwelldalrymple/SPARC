# Benchmark: SPARC-2 experiments vs basic networks (2026-11-02 03:29)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 1 epochs, seeds 1, 2. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **87.8%** ± 0.1 | 87.9% / 87.8% | 0.440 | 24,410 | 24,242 | 0.031 | 3.60 | 3,623 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **86.7%** ± 2.1 | 85.2% / 88.2% | 0.453 | 24,578 | 53,672 | 2.242 | 3.53 | 1,616 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **82.1%** ± 3.7 | 84.7% / 79.5% | 0.712 | 21,057 | 23,286 | 2.172 | 3.90 | 3,526 |
| sparc-guided | SPARC with guided rewiring: grow where the error says (starting at 0), prune the weakest | **80.3%** ± 1.0 | 81.0% / 79.6% | 0.730 | 21,064 | 23,792 | 2.232 | 3.81 | 3,374 |
| sparc-static | SPARC neurons frozen in place, no rewiring | **78.3%** ± 4.6 | 81.6% / 75.0% | 0.787 | 20,981 | 23,014 | 1.931 | 3.73 | 3,403 |
| SPARC-2 experiments | SPARC, full model | **75.2%** ± 0.4 | 75.4% / 74.9% | 0.823 | 21,516 | 29,698 | 2.300 | 3.49 | 2,531 |
| sparc-settle | SPARC with a critical period: rewiring and movement fade; strong links consolidate | **72.9%** ± 2.6 | 74.8% / 71.1% | 0.812 | 21,009 | 23,926 | 2.146 | 3.47 | 3,048 |
| sparc-learned | SPARC with learned movement: the error moves the neurons (collisions and personal space stay) | **60.7%** ± 7.1 | 65.8% / 55.6% | 1.101 | 21,392 | 26,915 | 2.251 | 2.84 | 2,255 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 |
|---|---|
| mlp-layout | 87.8% |
| snn-standard | 86.7% |
| sparc-2 | 82.1% |
| sparc-guided | 80.3% |
| sparc-static | 78.3% |
| SPARC-2 experiments | 75.2% |
| sparc-settle | 72.9% |
| sparc-learned | 60.7% |
