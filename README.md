# Private AI Infrastructure Lab

**Can a single NVIDIA T4 support a network engineering copilot?** I tested Qwen 3B and 7B on Cisco-style BGP faults, measured inference performance and modeled the cost of hosting the service.

![Four requests finished in 7.83 seconds batched versus 19.54 serially. Qwen 7B with retrieval solved 6 of 12 cases. The AS rule solved 12.](assets/findings.svg)

**My recommendation** — Let Python verify the peer AS numbers. Use the model to explain the finding and keep changes under engineer review. With retrieval, the 7B model passed all four healthy checks but corrected only **2 of 8 faults**.

[Inspect the copilot](labs/07_network_copilot/07_network_copilot.ipynb) · [Check the batch timings](labs/08_batching/results/load_summary.csv) · [Review the cost assumptions](labs/10_ownership_cost/results/inputs.json)

## Explore the experiments

| Infrastructure | Diagnosis | Deployment |
|---|---|---|
| [01 GPU benchmark](labs/01_gpu_benchmark/) | [05 BGP accuracy](labs/05_bgp_accuracy/) | [09 Commercial assistants](labs/09_commercial_assistants/) |
| [02 LLM inference](labs/02_llm_inference/) | [06 Retrieval](labs/06_retrieval/) | [10 Ownership cost](labs/10_ownership_cost/) |
| [03 Quantization](labs/03_quantization/) | [07 Network copilot](labs/07_network_copilot/) | [11 Capacity plan](labs/11_capacity_plan/) |
| [04 Model size](labs/04_model_size/) | [08 Batching](labs/08_batching/) | [12 Investment decision](labs/12_investment_decision/) |

Each lab includes a notebook, Python source and recorded results. The commercial trial used grouped prompts. The cost study uses editable assumptions.

[Run the labs and review limitations](METHODS.md) · [Hassen Siad](https://github.com/chmod777)
