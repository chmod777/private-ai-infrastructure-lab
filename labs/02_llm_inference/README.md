# 02 · LLM inference

## Why does a long question take longer to answer?

Inference is what happens when a trained model reads your question and generates a reply. The model reads text in small pieces called tokens. A token can be a word, part of a word or even a punctuation mark.

![1.60 s Until the first token appears. Input tokens and first response time (ms). 128 56, 512 180, 1 024 352, 2 048 719, 4 096 1597](overview.svg)

Imagine pasting a full router configuration instead of a few lines. With Qwen 3B, the wait for the first token rose from 56 ms at 128 input tokens to 1.60 seconds at 4,096. Each point is the median of three runs.

The model also keeps earlier calculations in GPU memory so it can reuse them. This storage, called the KV cache, grew by 36 KiB per token and reached 288 MiB at 8,192 tokens.

[Response times](results/inference_benchmark_summary.csv) · [Cache measurements](results/kv_cache_validation.csv)

## Run the experiment

GPU · Use a fresh Colab T4 runtime.

[Notebook](02_llm_inference.ipynb) · [Python source](02_llm_inference.py) · [Recorded results](results/) · [All labs](../../README.md)
