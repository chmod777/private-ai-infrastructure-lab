# 06 · Retrieval

## Does a troubleshooting guide help?

I gave the model a small library of five troubleshooting notes. Before each question, a search picked the note with the closest vocabulary and added it to the prompt. This technique is called retrieval-augmented generation (RAG). It leaves the model’s weights unchanged.

![+1 Extra correct answer with 7B. Correct answers across 12 prompts. 3B alone 3, 3B + note 4, 7B alone 5, 7B + note 6](overview.svg)

For Qwen 7B, two wrong answers became correct and one correct answer became wrong. Nine stayed the same. The net gain was one correct answer on the same 12 prompts used in lab 05.

The search selected the same relevant note every time. The model still missed six of eight faults, even with the rule in front of it.

[Before and after](results/pairs.csv) · [Five notes](results/runbook.json)

## Run the experiment

GPU · Use a fresh Colab T4 runtime.

[Notebook](06_retrieval.ipynb) · [Python source](06_retrieval.py) · [Recorded results](results/) · [All labs](../../README.md)
