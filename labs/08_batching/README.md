# 08 · Batching

## What happens when four engineers ask at once?

A server can answer requests one at a time or group them into a batch so the GPU works on several replies together. I timed how long it took for the last of four replies to finish.

![7.83 s Time to finish four replies. Time until the last reply (seconds). In sequence 19.54, One batch 7.83](overview.svg)

With Qwen 7B, four requests took 19.54 seconds in sequence and 7.83 seconds as one batch. Each request contained 512 input tokens and generated 64 output tokens. The chart shows the median of three runs.

The group finished sooner. An individual user might still wait longer for the first reply. A live service would also need a test with requests arriving at different times.

[Batch sizes and timings](results/load_summary.csv) · [Individual runs](results/load_trials.csv)

## Run the experiment

GPU · Use a fresh Colab T4 runtime.

[Notebook](08_batching.ipynb) · [Python source](08_batching.py) · [Recorded results](results/) · [All labs](../../README.md)
