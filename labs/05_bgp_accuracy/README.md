# 05 · BGP accuracy

## Can the model identify which router needs a fix?

BGP lets networks exchange routes. Each independent network has an identifier called an autonomous system (AS) number. In this example, each router’s remote AS must match the other router’s local AS.

![1 of 8 Faults fixed by Qwen 7B. Correct answers across 12 prompts. Qwen 3B 3, Qwen 7B 5](overview.svg)

If R1 expects 65003 while R2 belongs to 65002, the fix belongs on R1. To score a point, the model had to name R1 and supply 65002. For a healthy pair, it had to leave both routers alone.

I showed six configurations twice, reversing the order of the routers. Qwen 7B passed all four healthy prompts but fixed only one of eight faults. Qwen 3B fixed none. The 12 prompts cover one specific mistake.

[All scored answers](results/baseline.csv)

## Run the experiment

GPU · Use a fresh Colab T4 runtime.

[Notebook](05_bgp_accuracy.ipynb) · [Python source](05_bgp_accuracy.py) · [Recorded results](results/) · [All labs](../../README.md)
