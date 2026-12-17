# 02 · LLM inference

Qwen 3B used 5.75 GiB for its FP16 weights. I measured how longer prompts affected first-token latency and checked the KV cache against the estimate of 36 KiB per token.

[Notebook](02_llm_inference.ipynb) · [Python source](02_llm_inference.py) · [Recorded results](results/) · [All labs](../../README.md)

GPU · Use a fresh Colab T4 runtime.
