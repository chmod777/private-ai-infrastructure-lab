# 04 · Model size

## What changes when the model gets bigger?

The 3B and 7B labels describe roughly how many billions of adjustable numbers each model learned during training. I used the same compact 4-bit format (NF4) for both models so they could run on one T4.

![5.45 GiB GPU memory for Qwen 7B. Time to first token (ms). Qwen 3B 235, Qwen 7B 616](overview.svg)

For a question of 512 tokens and a reply of 128, the larger model took 616 ms to start answering, compared with 235 ms for 3B. Once it started, 7B generated 17.69 tokens per second versus 16.36 for 3B.

I also read six troubleshooting replies. The larger model found one router fault but blamed the wrong router when I moved the fault to the other side. Lab 05 tests that pattern systematically.

[Five-run medians](results/summary.csv) · [Answer review](results/review.csv)

## Run the experiment

GPU · Use a fresh Colab T4 runtime.

[Notebook](04_model_size.ipynb) · [Python source](04_model_size.py) · [Recorded results](results/) · [All labs](../../README.md)
