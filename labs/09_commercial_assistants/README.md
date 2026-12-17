# 09 · Commercial assistants

## How did the chat services handle the same puzzle?

I pasted all 12 router cases into each chat interface in a single message. This notebook reads the saved replies and checks the proposed router and network number against the answer key. You can repeat the scoring offline.

![10 of 12 Correct in the Mistral session. Correct cases per chat session. ChatGPT 12, Gemini 12, Claude 12, Mistral 10](overview.svg)

Three services answered all 12 correctly. In cases C04 and C10, the Mistral interface returned the right router but used its own network number where the neighbour’s number belonged.

These scores describe individual sessions. I could not verify the underlying model behind the Mistral interface. Qwen received one case per prompt, so a direct ranking would mix two different tests.

[Shared question](results/prompt.txt) · [Case scores](results/scores.csv)

## Explore the files

CPU · No paid calls.

[Notebook](09_commercial_assistants.ipynb) · [Python source](09_commercial_assistants.py) · [Recorded results](results/) · [All labs](../../README.md)
