# Benchmark: SPARC-4 norm mnist vs basic networks (2026-11-02 11:01)

Same data for every model: trained on 40,000 MNIST images, tested on 2,000 held-out images it never trained on. Batches of 64, 3 epochs, seeds 1, 2, 3. Baselines: Adam 0.001. SPARC: its dataset defaults. Accuracy = held-out accuracy at the end (mean ± sd over seeds).
Timing: each model alone, 4 CPU threads, training only. Operations per image: multiply-adds (ordinary nets) or synaptic operations + input weights (SPARC).

| Model | What it is | Held-out accuracy | Per seed | Held-out loss | Learned numbers | Operations / image | ms / training image | Acc. per 1k learned | Acc. per 1M ops |
|---|---|---|---|---|---|---|---|---|---|
| cnn | small convolutional net (built-in image knowledge: the ceiling) | **97.9%** ± 0.1 | 98.0% / 98.0% / 97.8% | 0.065 | 20,522 | 337,024 | 0.110 | 4.77 | 290 |
| mlp-128 | dense relu net 784 -> 128 -> 10 (4x the size) | **96.4%** ± 0.3 | 96.8% / 96.3% / 96.2% | 0.123 | 101,770 | 101,632 | 0.008 | 0.95 | 949 |
| mlp-w2 | dense relu net, the same layout (121-36 -> 10) | **96.1%** ± 0.4 | 96.4% / 96.4% / 95.6% | 0.129 | 99,747 | 99,580 | 0.010 | 0.96 | 965 |
| mlp-layout | dense relu net, SPARC's neuron layout (25-36-36-36-25 -> 10) | **94.4%** ± 0.5 | 94.2% / 94.9% / 94.0% | 0.190 | 24,410 | 24,242 | 0.009 | 3.87 | 3,893 |
| sparc-4 | SPARC-4: SPARC-3 in a wide layout, 121-36 (157 neurons, fewer than 158) | **93.0%** ± 0.3 | 92.8% / 93.3% / 92.8% | 0.241 | 96,328 | 103,031 | 0.450 | 0.97 | 902 |
| snn-w2 | standard spiking net in the layout 121-36 (the fair peer for SPARC-3-w2) | **92.0%** ± 1.1 | 92.5% / 92.7% / 90.7% | 0.278 | 99,914 | 152,915 | 0.088 | 0.92 | 601 |
| logistic | one dense layer 784 -> 10 (the floor) | **91.7%** ± 0.1 | 91.8% / 91.6% / 91.7% | 0.326 | 7,850 | 7,840 | 0.004 | 11.68 | 11,696 |
| sparc-3 | SPARC-3: SPARC-2 + 3x faster conduction (myelin) + answer read from the answer neurons' charge | **89.5%** ± 0.5 | 89.0% / 89.9% / 89.7% | 0.377 | 21,027 | 23,996 | 0.417 | 4.26 | 3,731 |
| snn-standard | standard spiking net: textbook spiking neurons, SPARC's layout, every connection, no space or physics | **88.3%** ± 1.2 | 87.9% / 89.5% / 87.3% | 0.399 | 24,578 | 48,109 | 0.078 | 3.59 | 1,835 |
| sparc-2 | SPARC with all three: guided rewiring, learned movement, critical period | **84.9%** ± 0.9 | 85.9% / 84.4% / 84.5% | 0.553 | 21,005 | 23,533 | 0.660 | 4.04 | 3,608 |

Held-out accuracy after each epoch (mean over seeds):

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| cnn | 96.4% | 97.5% | 97.9% |
| mlp-128 | 95.2% | 96.0% | 96.4% |
| mlp-w2 | 94.6% | 95.5% | 96.1% |
| mlp-layout | 91.8% | 93.7% | 94.4% |
| sparc-4 | 91.9% | 92.5% | 93.0% |
| snn-w2 | 90.3% | 91.6% | 92.0% |
| logistic | 90.8% | 91.5% | 91.7% |
| sparc-3 | 86.5% | 88.2% | 89.5% |
| snn-standard | 83.8% | 86.8% | 88.3% |
| sparc-2 | 78.4% | 83.5% | 84.9% |
