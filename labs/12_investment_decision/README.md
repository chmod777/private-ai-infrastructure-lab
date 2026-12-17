# 12 · Investment decision

## Should the company buy servers or use a hosted service?

I compared four ways to provide an assistant. A company can buy servers, rent cloud GPUs, pay an API provider for each unit of text processed, or buy subscriptions for employees. The example starts with 100 users and adds 20% each year.

![€49,177 Three-year API estimate. Three-year ownership cost (EUR). On-site 183963, Cloud GPU 159630, API 49177, Subscriptions 115764](overview.svg)

The API has the lowest estimated cost here. The comparison assumes 2,000 input tokens and 500 output tokens per request. Lab 08 tested 512 and 64, so its timings cannot establish how many servers this workload needs.

I’d pilot the read-only router check first. Before committing to a provider, test representative requests at peak demand, check which data can leave the company and compare the cost per correct answer.

[Decision brief](results/decision.html) · [Cost scenarios](../10_ownership_cost/results/tco.csv)

## Explore the files

CPU · No paid calls.

[Notebook](12_investment_decision.ipynb) · [Python source](12_investment_decision.py) · [Recorded results](results/) · [All labs](../../README.md)
