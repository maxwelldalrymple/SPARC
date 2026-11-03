# Benchmark: SPARC-3 sweep experiments vs basic networks (2026-11-02 04:07)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 1 epochs, seeds 1, 2. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: side by side, so times are NOT comparable, 1 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **87.8%** ± 0.1 | 87.9% / 87.8% | 0.440 | 24,410 | 24,242 | 0.045 | 3.60 | 3,623 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **86.7%** ± 2.1 | 85.2% / 88.2% | 0.453 | 24,578 | 53,672 | 3.695 | 3.53 | 1,616 |
| s2-fast | SPARC-2 with 3x faster conduction (myelin): shorter delays | **84.8%** ± 2.5 | 86.6% / 83.0% | 0.582 | 21,039 | 23,285 | 3.736 | 4.03 | 3,642 |
| s2-window | SPARC-2 looking at each image for 120 ms instead of 60 | **84.5%** ± 0.0 | 84.5% / 84.5% | 0.532 | 21,020 | 26,934 | 4.187 | 4.02 | 3,138 |
| s2-voltage | SPARC-2 reading the answer from the answer neurons' charge, not spike counts | **83.3%** ± 1.4 | 82.3% / 84.3% | 0.624 | 21,060 | 23,739 | 3.647 | 3.96 | 3,509 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **82.1%** ± 3.7 | 84.7% / 79.5% | 0.712 | 21,057 | 23,286 | 3.619 | 3.90 | 3,526 |
| s2-reach | SPARC-2 whose guided growth may make shortcuts to any later layer | **82.1%** ± 3.7 | 84.7% / 79.5% | 0.712 | 21,057 | 23,317 | 3.610 | 3.90 | 3,521 |
| s2-nodale | SPARC-2 without Dale's law (a neuron may excite and inhibit) | **82.0%** ± 1.6 | 83.1% / 80.8% | 0.642 | 21,019 | 23,413 | 3.494 | 3.90 | 3,500 |
| s2-dense | SPARC-2 starting with 50% of possible connections instead of 20% | **73.4%** ± 10.4 | 80.7% / 66.0% | 0.813 | 22,264 | 28,454 | 4.043 | 3.29 | 2,578 |
| s2-gain | SPARC-2 with stronger signals (x2.5): neurons fire more, finer spike counts | **61.8%** ± 1.3 | 60.9% / 62.7% | 1.121 | 21,134 | 29,082 | 3.656 | 2.93 | 2,126 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 |
|---|---|
| mlp-layout | 87.8% |
| snn-standard | 86.7% |
| s2-fast | 84.8% |
| s2-window | 84.5% |
| s2-voltage | 83.3% |
| sparc-2 | 82.1% |
| s2-reach | 82.1% |
| s2-nodale | 82.0% |
| s2-dense | 73.4% |
| s2-gain | 61.8% |
