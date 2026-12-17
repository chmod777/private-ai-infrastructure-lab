# Run the experiments

Download the numbered `.ipynb` file from any lab and open it in Colab. Select a T4 for labs 01 to 08 or a CPU for labs 09 to 12. Run all cells in a fresh session. Save the results before disconnecting. Lab 09 writes `batch_review.csv` in the working directory.

Each folder also contains Python source and the original measurements. Use the notebooks for widgets and automatic downloads. All router configurations are synthetic.

## Reference environment

The GPU runs used Linux, Python 3.13, PyTorch 2.14.1+cu130, Transformers 5.24.1 and Accelerate 1.16.0. Quantized runs used bitsandbytes 0.51.0. The [checkpoint record](labs/04_model_size/results/environment.json) lists both model revisions. The notebooks download model weights separately. Check the upstream licenses before deploying either model.

## How I measured performance

**GPU timing.** I used one CPU thread and excluded transfers. The short test used a host clock. The sustained test used CUDA events. Power limits affected the GPU during parts of the run, but the two timing methods make it hard to isolate their contribution. I recovered lab 01 from a Colab HTML export and rebuilt the environment check, FP16 smoke test and plotting helpers. The archived charts and CSVs come from the original run.

**Memory and inference.** Lab 02 measures first-token latency, decode rate and KV cache size. The scores in its commentary refer to the original answers. Lab 03 varies precision with the model fixed. Lab 04 varies model size at NF4. Both report medians after warm-up. See the [manual review of six answers](labs/04_model_size/results/review.csv).

**Batching.** In [lab 08](labs/08_batching/), four requests arrived together. Each had 512 input and 64 output tokens. I measured the time until the last reply, first in a queue and then as a single batch. Production traffic will have different arrival times and prompt lengths.

## What counts as a correct diagnosis?

The answer must identify both the router and the replacement AS. For a healthy pair, the expected answer is `NONE` with a null AS. I tested six configurations twice, reversing the router order. This gives 12 prompts covering six underlying cases.

- Lab 05 contains the baseline from lab 06. Count it once. Every retrieval query returned the same note, so the experiment tests how well the model applies that rule.
- Lab 07 checks one eBGP peering rule. Matching AS numbers alone cannot establish that the session is up. The demo expects plain JSON, so Markdown fences can also cause a parsing failure.
- Lab 09 gave each commercial assistant all 12 cases in one prompt. Qwen saw them individually. Different prompt formats limit what a direct comparison can tell us.

## Cost assumptions

Labs 10 to 12 each include the same cost model so they can run independently. Keep the assumptions consistent across runs. The scenario uses 2,000 input and 500 output tokens per request. Test that workload before using the lab results to size a fleet.

Open [the decision brief](labs/12_investment_decision/results/decision.html) locally to view the tables. Replace the illustrative hardware and staffing figures with your own quotes and loaded labor rates.
