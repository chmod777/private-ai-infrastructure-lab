# 07 · Network copilot

## Which router should the engineer change?

This read-only tool compares what each router expects with the network number its neighbour actually uses. Python checks both directions. You can also ask Qwen 7B for a second opinion.

![R1 expects 65003 instead of 65002. R2 correctly expects 65001.](overview.svg)

R1 belongs to network 65001 and expects 65003. R2 belongs to 65002 and expects 65001. R2 already has the right value. Only R1 needs a change, from **65003 to 65002**. Qwen suggested changing R2 instead.

The Python rule passed all 12 prompts. It checks one relationship between two numbers. It cannot tell whether the connection is up, and it sends no commands to either router.

[Worked example](results/demo.json) · [Rule tests](results/rule_checks.json)

## Run the experiment

GPU · Use a fresh Colab T4 runtime.

[Notebook](07_network_copilot.ipynb) · [Python source](07_network_copilot.py) · [Recorded results](results/) · [All labs](../../README.md)
