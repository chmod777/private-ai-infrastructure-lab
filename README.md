# Private AI Infrastructure Lab

Can a small AI assistant spot a router configuration error? I tested two versions of Qwen on a single NVIDIA T4 graphics card. The labels 3B and 7B refer to roughly three and seven billion model parameters.

The routers use BGP to exchange routes between networks. Each network has an identifier called an autonomous system (AS) number. If one router expects its neighbour to use 65003 and the neighbour actually uses 65002, can the assistant tell an engineer which side to fix?

![Four requests finished in 7.83 seconds batched versus 19.54 serially. Qwen 7B with retrieval solved 6 of 12 cases. The AS rule solved 12.](assets/findings.svg)

**I’d use Python to check the network numbers.** With a troubleshooting note in the prompt, Qwen 7B identified all four healthy configurations but corrected only **2 of 8 faults**. The Python check got all 12 cases right. I’d use the model to explain the result and leave configuration changes to the engineer.

[Inspect the copilot](labs/07_network_copilot/) · [Check the batch timings](labs/08_batching/results/load_summary.csv) · [Review the cost assumptions](labs/10_ownership_cost/results/inputs.json)

## Explore the experiments

| Infrastructure | Diagnosis | Deployment |
|---|---|---|
| [01 GPU benchmark](labs/01_gpu_benchmark/) | [05 BGP accuracy](labs/05_bgp_accuracy/) | [09 Commercial assistants](labs/09_commercial_assistants/) |
| [02 LLM inference](labs/02_llm_inference/) | [06 Retrieval](labs/06_retrieval/) | [10 Ownership cost](labs/10_ownership_cost/) |
| [03 Quantization](labs/03_quantization/) | [07 Network copilot](labs/07_network_copilot/) | [11 Capacity plan](labs/11_capacity_plan/) |
| [04 Model size](labs/04_model_size/) | [08 Batching](labs/08_batching/) | [12 Investment decision](labs/12_investment_decision/) |

Each lab includes a notebook, Python source and results. For the business case, you can change the hardware prices, staffing and electricity rates.

[Run the labs and review limitations](METHODS.md) · [Hassen Siad](https://github.com/chmod777)
