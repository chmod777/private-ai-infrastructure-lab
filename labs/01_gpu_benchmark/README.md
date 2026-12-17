# 01 · GPU benchmark

## How fast is the GPU under sustained load?

Language models spend much of their time multiplying grids of numbers called matrices. I timed the same calculation on one processor thread and on a Tesla T4 graphics card (GPU). FP32 and FP16 mean each number uses 32 or 16 bits.

![18.87 TFLOP/s under sustained load. FP16 throughput in TFLOP/s. Short run 38.02, Sustained 18.87](overview.svg)

For two 4,096 × 4,096 matrices, the median time fell from 1,089 ms on the CPU to 37.14 ms on the GPU at FP32. Switching the GPU to FP16 brought it down to 3.615 ms. These timings exclude data transfers.

A trillion operations per second is one TFLOP/s. The sustained test used a different timing method, so the gap alone cannot explain why performance changed or predict chatbot speed.

[Short run](results/cpu_gpu_benchmark.csv) · [Sustained run](results/gpu_investigation_summary.csv)

## Run the experiment

GPU · Use a fresh Colab T4 runtime.

[Notebook](01_gpu_benchmark.ipynb) · [Python source](01_gpu_benchmark.py) · [Recorded results](results/) · [All labs](../../README.md)
