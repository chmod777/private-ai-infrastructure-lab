# Reproduction guide

Choose one numbered folder. Download its numbered .ipynb and import it in Colab. Select a fresh T4 for 01–08 or CPU for 09–12. Run all cells. Each notebook contains its own setup. Use a separate working directory per run. Keep the results ZIP before releasing a runtime. Lab 09 writes batch_review.csv locally. Never upload real customer configurations.

The .py exports are cell-by-cell Python sources. Use the notebooks for interactive widgets and Colab downloads. GPU scripts require Linux, NVIDIA drivers and a compatible PyTorch environment. The reference run used Python 3.13, PyTorch 2.14.1+cu130, Transformers 5.24.1, Accelerate 1.16.0 and bitsandbytes 0.51.0. See environment.json in recorded runs. Check each model's upstream license before use. No model weights are distributed.

## What was measured

- 01 uses one CPU thread and excludes transfers. The short and sustained tests use different timers. Power capping occurred, but the counters alone cannot explain the performance gap. The source was recovered from a Colab HTML export. The environment check, FP16 smoke test and plotting helpers were reconstructed. Original CSVs and charts are preserved.
- 02 measures FP16 inference, prompt sensitivity and KV tensor size. The export now follows the cache test. Historical scores describe the original responses, not a new run.
- 03–04 separate precision from model size. Reported speed is the median after warm-up. The 04 source includes the GiB conversion fix. Inspect the manual assessment in 04/results via the lab index.
- 05 extracts the baseline from the paired experiment. 06 repeats baseline and retrieval to compare matched decisions. Do not count those baseline runs twice. The same note was retrieved for every prompt. This tests instruction use on a narrow task.
- 07 checks a single eBGP invariant. It cannot certify session health. The demonstration checks raw JSON strictly. Inspect the answer if Markdown fencing prevents parsing.
- 08 uses synchronized arrivals and static batches. The 2.49× throughput ratio compares four requests with four serial jobs, each 512 tokens in and 64 out. It does not predict production concurrency.
- 09 scores a separate grouped trial. The four product labels are user reports. No direct ranking against isolated Qwen prompts is warranted.
- 10–12 share self-contained copies of the same model so each can run independently. Keep edits synchronized. The scenario assumes 2,000 input and 500 output tokens per request. Validate that workload before procurement. Hardware and staffing are illustrative. No live quotes or production SLAs are implied.

## Read the evidence offline

Open labs/12_investment_decision/results/decision.html locally. In each folder, results/ contains recorded evidence from the original campaign. Notebook outputs and runtime metadata have been removed for readability. Reruns can differ.
