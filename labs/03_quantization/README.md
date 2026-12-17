# 03 · Quantization

## Can the same model use less GPU memory?

A model stores what it learned as numbers called weights. Quantization packs those numbers into fewer bits. I loaded Qwen 3B three ways, using 16 bits (FP16), 8 bits (INT8) and a 4-bit format (NF4).

![64.5% Less GPU memory with NF4. GPU memory after loading (GiB). FP16 5.756, INT8 3.168, NF4 2.046](overview.svg)

NF4 freed about 3.71 GiB of GPU memory compared with FP16. That space could hold more conversation history or help fit a larger model on the same card.

There was a speed trade-off on this T4. Once generation started, FP16 produced 22.26 tokens per second, NF4 produced 16.25 and INT8 produced 5.45. I’d choose FP16 for speed when memory allows.

[Memory and speed](results/summary.csv) · [Test question](results/prompt.txt)

## Run the experiment

GPU · Use a fresh Colab T4 runtime.

[Notebook](03_quantization.ipynb) · [Python source](03_quantization.py) · [Recorded results](results/) · [All labs](../../README.md)
