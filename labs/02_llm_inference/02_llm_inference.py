from IPython.display import display

# %%
import torch
import transformers
import accelerate
import platform
import shutil
import psutil
import time
import gc
import pandas as pd

from pathlib import Path

print("=" * 65)
print("PRIVATE AI INFRASTRUCTURE LAB")
print("LLM Deployment & Inference")
print("=" * 65)

# Validate GPU availability
assert torch.cuda.is_available(), "GPU runtime required"

# Global configuration
DEVICE = "cuda:0"
DTYPE = torch.float16
MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"

GiB = 1024**3

# Hardware discovery
gpu = torch.cuda.get_device_properties(0)

free_vram, total_vram = torch.cuda.mem_get_info()

ram = psutil.virtual_memory()
disk = shutil.disk_usage("/")

# Results directory
output_dir = Path("inference_results")
output_dir.mkdir(exist_ok=True)

print("\n[1] Software Environment")

print(f"Python         : {platform.python_version()}")
print(f"PyTorch        : {torch.__version__}")
print(f"CUDA           : {torch.version.cuda}")
print(f"Transformers   : {transformers.__version__}")
print(f"Accelerate     : {accelerate.__version__}")

print("\n[2] Hardware Environment")

print(f"GPU            : {gpu.name}")
print(f"Total VRAM     : {total_vram / GiB:.2f} GiB")
print(f"Available VRAM : {free_vram / GiB:.2f} GiB")
print(f"Available RAM  : {ram.available / GiB:.2f} GiB")
print(f"Available Disk : {disk.free / GiB:.2f} GiB")

print("\n[3] Deployment Configuration")

print(f"Model          : {MODEL_ID}")
print(f"Precision      : {DTYPE}")
print(f"Target Device  : {DEVICE}")

assert free_vram / GiB >= 8, "Insufficient free GPU memory"
assert disk.free / GiB >= 10, "Insufficient disk space"

print("\nEnvironment validation successful.")

# %%
from transformers import AutoConfig

print("=" * 65)
print("MODEL ARCHITECTURE DISCOVERY")
print("=" * 65)

# Retrieve model configuration
config = AutoConfig.from_pretrained(
    MODEL_ID,
    trust_remote_code=False
)

print("\n[1] Model Architecture")

print(f"Model Type          : {config.model_type}")
print(f"Architecture        : {config.architectures}")
print(f"Hidden Size         : {config.hidden_size}")
print(f"Intermediate Size   : {config.intermediate_size}")
print(f"Transformer Layers  : {config.num_hidden_layers}")

print("\n[2] Attention Mechanism")

print(f"Attention Heads     : {config.num_attention_heads}")
print(f"Key-Value Heads     : {config.num_key_value_heads}")

head_dim = getattr(config, "head_dim", None)

if head_dim is None:
    head_dim = config.hidden_size // config.num_attention_heads

print(f"Head Dimension      : {head_dim}")

print("\n[3] Context & Vocabulary")

print(f"Max Context Length  : {config.max_position_embeddings}")
print(f"Vocabulary Size     : {config.vocab_size}")

print("\n[4] Model Configuration")

print(f"Original Dtype      : {getattr(config, 'dtype', None)}")
print(f"Tied Embeddings     : {config.tie_word_embeddings}")

print("\nModel architecture discovery completed.")

# %%
print("=" * 70)
print("THEORETICAL GPU MEMORY SIZING")
print("=" * 70)

# Model parameters
PARAMETERS = 3.09e9

BYTES_PER_VALUE = torch.empty(
    (),
    dtype=DTYPE
).element_size()

# Capacity planning assumptions
SAFETY_MARGIN = 0.15

AVAILABLE_VRAM_GIB = free_vram / GiB

USABLE_VRAM_GIB = (
    AVAILABLE_VRAM_GIB * (1 - SAFETY_MARGIN)
)

# Model weights
weights_gib = (
    PARAMETERS * BYTES_PER_VALUE / GiB
)

# KV Cache per token
kv_bytes_per_token = (
    2
    * config.num_hidden_layers
    * config.num_key_value_heads
    * head_dim
    * BYTES_PER_VALUE
)

print("\n[1] Model Memory Requirements")

print(f"Model parameters       : {PARAMETERS / 1e9:.2f} B")
print(f"Bytes per parameter    : {BYTES_PER_VALUE}")
print(f"Estimated weights      : {weights_gib:.3f} GiB")
print(f"KV Cache per token     : {kv_bytes_per_token / 1024:.2f} KiB")

print("\n[2] GPU Capacity")

print(f"Available VRAM         : {AVAILABLE_VRAM_GIB:.2f} GiB")
print(f"Planning reserve       : {SAFETY_MARGIN:.0%}")
print(f"Usable VRAM budget     : {USABLE_VRAM_GIB:.2f} GiB")

print(
    f"Remaining KV budget    : "
    f"{USABLE_VRAM_GIB - weights_gib:.2f} GiB"
)

# Capacity planning scenarios
context_lengths = [
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768
]

concurrency_levels = [1, 2, 4, 8, 16, 32]

results = []

for context in context_lengths:

    row = {
        "Context_Tokens": context
    }

    for batch in concurrency_levels:

        kv_gib = (
            kv_bytes_per_token
            * context
            * batch
            / GiB
        )

        total_gib = weights_gib + kv_gib

        row[f"{batch} seq"] = total_gib

    results.append(row)

df_capacity = pd.DataFrame(results)

df_capacity.set_index(
    "Context_Tokens",
    inplace=True
)

# Conditional formatting
def memory_status(value):

    if value > AVAILABLE_VRAM_GIB:
        return "background-color: #FECACA; color: #991B1B"

    elif value > USABLE_VRAM_GIB:
        return "background-color: #FEF3C7; color: #92400E"

    else:
        return "background-color: #D1FAE5; color: #065F46"


print("\n[3] Memory Capacity Matrix (GiB)")

display(
    df_capacity.style
    .format("{:.2f}")
    .map(memory_status)
)

print("\nGreen  : Within planning budget")
print("Yellow : Within available VRAM but exceeds planning budget")
print("Red    : Exceeds available GPU memory")

# Export results
df_capacity.to_csv(
    output_dir / "theoretical_memory_sizing.csv"
)

print("\nMemory sizing completed successfully.")

# %%
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

NAVY = "#102A43"
GREY = "#64748B"

GREEN = "#A7E4CE"
AMBER = "#FAD58A"
RED = "#F5A6A6"

values = df_capacity.values

# Classify memory requirements
status = np.where(
    values > AVAILABLE_VRAM_GIB,
    2,
    np.where(values > USABLE_VRAM_GIB, 1, 0)
)

cmap = ListedColormap([
    GREEN,
    AMBER,
    RED
])

fig, ax = plt.subplots(figsize=(13, 8))

ax.imshow(
    status,
    cmap=cmap,
    vmin=0,
    vmax=2,
    aspect="auto"
)

# Axis labels
ax.set_xticks(
    np.arange(len(df_capacity.columns))
)

ax.set_xticklabels(
    concurrency_levels,
    fontsize=11
)

ax.set_yticks(
    np.arange(len(df_capacity.index))
)

ax.set_yticklabels(
    [f"{n:,}" for n in df_capacity.index],
    fontsize=11
)

# Cell annotations
for i in range(values.shape[0]):

    for j in range(values.shape[1]):

        ax.text(
            j,
            i,
            f"{values[i, j]:.2f}",
            ha="center",
            va="center",
            color=NAVY,
            fontsize=12,
            fontweight="bold"
        )

# White cell borders
ax.set_xticks(
    np.arange(-0.5, values.shape[1], 1),
    minor=True
)

ax.set_yticks(
    np.arange(-0.5, values.shape[0], 1),
    minor=True
)

ax.grid(
    which="minor",
    color="white",
    linewidth=3
)

ax.tick_params(
    which="minor",
    bottom=False,
    left=False
)

for spine in ax.spines.values():
    spine.set_visible(False)

ax.set_xlabel(
    "Concurrent Sequences",
    fontsize=12,
    labelpad=15,
    color=NAVY
)

ax.set_ylabel(
    "Context Length (tokens)",
    fontsize=12,
    labelpad=15,
    color=NAVY
)

fig.suptitle(
    "LLM GPU Memory Capacity Planning",
    x=0.10,
    y=0.97,
    ha="left",
    fontsize=21,
    fontweight="bold",
    color=NAVY
)

fig.text(
    0.10,
    0.91,
    f"Qwen2.5-Coder 3B | FP16 | Tesla T4 | "
    f"{AVAILABLE_VRAM_GIB:.2f} GiB available | "
    f"15% planning reserve",
    fontsize=11,
    color=GREY
)

legend = [
    Patch(facecolor=GREEN, label="Within planning budget"),
    Patch(facecolor=AMBER, label="Limited headroom"),
    Patch(facecolor=RED, label="Exceeds available VRAM")
]

fig.legend(
    handles=legend,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.055),
    ncol=3,
    frameon=False
)

fig.text(
    0.10,
    0.025,
    "Private AI Infrastructure Lab | Hassen Siad | "
    "Estimated model weights + KV Cache (GiB)",
    fontsize=9,
    color=GREY
)

fig.subplots_adjust(
    top=0.86,
    bottom=0.21,
    left=0.12,
    right=0.97
)

for extension in ["png", "svg"]:

    fig.savefig(
        output_dir / f"01_gpu_memory_capacity.{extension}",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

plt.show()

# %%
from huggingface_hub import snapshot_download
from pathlib import Path
import time

print("=" * 65)
print("MODEL DOWNLOAD")
print("=" * 65)

print(f"\nModel ID : {MODEL_ID}")

print("\nDownloading model artifacts...\n")

download_start = time.perf_counter()

# Download model weights and configuration
model_path = snapshot_download(
    repo_id=MODEL_ID,
    allow_patterns=[
        "*.safetensors",
        "*.json",
        "*.txt",
        "*.model",
        "*.jinja"
    ]
)

download_duration = time.perf_counter() - download_start

model_path = Path(model_path)

# Inventory downloaded files
files_info = []

for file in sorted(model_path.rglob("*")):

    if file.is_file():

        files_info.append({
            "Filename": file.name,
            "Size_MiB": file.stat().st_size / 1024**2
        })

df_files = pd.DataFrame(files_info)

total_size_gib = df_files["Size_MiB"].sum() / 1024

# Model weights only
weights_size_gib = sum(
    file.stat().st_size
    for file in model_path.rglob("*.safetensors")
) / GiB

assert weights_size_gib > 0, "Model weights not found"

print("\n[1] Downloaded Files")

display(df_files.round(3))

print("\n[2] Download Summary")

print(f"Model ID          : {MODEL_ID}")
print(f"Model Revision    : {model_path.name}")
print(f"Total Files       : {len(df_files)}")
print(f"Total Size        : {total_size_gib:.3f} GiB")
print(f"Model Weights     : {weights_size_gib:.3f} GiB")
print(f"Download Duration : {download_duration:.2f} seconds")

df_files.to_csv(
    output_dir / "model_files_inventory.csv",
    index=False
)

print("\nModel download completed successfully.")

# %%
from transformers import AutoModelForCausalLM, AutoTokenizer

print("=" * 65)
print("GPU MODEL DEPLOYMENT")
print("=" * 65)

# Clear a previous model if this cell is rerun
if "model" in globals():
    del model

gc.collect()
torch.cuda.empty_cache()
torch.cuda.synchronize()

# Capture initial GPU memory
free_before, total_memory = torch.cuda.mem_get_info()

allocated_before = torch.cuda.memory_allocated()

torch.cuda.reset_peak_memory_stats()

print("\n[1] Initial GPU Memory")

print(f"Free VRAM      : {free_before / GiB:.3f} GiB")
print(f"Allocated VRAM : {allocated_before / GiB:.3f} GiB")

# Load tokenizer
print("\n[2] Loading Tokenizer")

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    local_files_only=True,
    trust_remote_code=False
)

print("Tokenizer loaded successfully.")

# Load model directly onto GPU
print("\n[3] Loading Model into GPU Memory")

loading_start = time.perf_counter()

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=DTYPE,
    device_map={"": 0},
    local_files_only=True,
    use_safetensors=True,
    trust_remote_code=False
)

# Enable evaluation mode
model.eval()

torch.cuda.synchronize()

loading_duration = time.perf_counter() - loading_start

# Model information
parameter_count = sum(
    p.numel() for p in model.parameters()
)

parameter_bytes = sum(
    p.numel() * p.element_size()
    for p in model.parameters()
)

# GPU memory measurements
free_after, _ = torch.cuda.mem_get_info()

allocated_after = torch.cuda.memory_allocated()
reserved_after = torch.cuda.memory_reserved()
peak_memory = torch.cuda.max_memory_allocated()

model_allocation_gib = (
    allocated_after - allocated_before
) / GiB

print("\n[4] Model Properties")

print(f"Architecture    : {model.__class__.__name__}")
print(f"Parameters      : {parameter_count:,}")
print(f"Parameters (B)  : {parameter_count / 1e9:.4f}")
print(f"Model Device    : {model.device}")
print(f"Model Precision : {model.dtype}")
print(f"Evaluation Mode : {not model.training}")
print(f"Loading Time    : {loading_duration:.2f} seconds")

print("\n[5] GPU Memory Measurements")

print(f"Parameter Size  : {parameter_bytes / GiB:.3f} GiB")
print(f"Model Allocation: {model_allocation_gib:.3f} GiB")
print(f"Allocated VRAM  : {allocated_after / GiB:.3f} GiB")
print(f"Reserved VRAM   : {reserved_after / GiB:.3f} GiB")
print(f"Peak VRAM       : {peak_memory / GiB:.3f} GiB")
print(f"Remaining VRAM  : {free_after / GiB:.3f} GiB")

# Validate deployment
assert all(
    p.device == torch.device(DEVICE)
    for p in model.parameters()
), "Some parameters are outside the target GPU"

assert all(
    p.dtype == DTYPE
    for p in model.parameters()
), "Unexpected parameter precision"

assert not model.training, "Evaluation mode is disabled"

print("\n" + "=" * 65)
print("GPU MODEL DEPLOYMENT SUCCESSFUL")
print("=" * 65)

# %%
print("=" * 65)
print("THEORETICAL VS ACTUAL MEMORY")
print("=" * 65)

actual_parameter_gib = parameter_bytes / GiB

device_memory_delta = (
    free_before - free_after
) / GiB

estimation_error = (
    abs(actual_parameter_gib - weights_gib)
    / weights_gib
) * 100

allocation_overhead = (
    model_allocation_gib - actual_parameter_gib
)

memory_report = pd.DataFrame({
    "Metric": [
        "Theoretical Model Weights",
        "Actual Parameter Memory",
        "Model GPU Allocation",
        "GPU Reserved Memory",
        "Peak GPU Allocation",
        "Device Memory Delta",
        "Remaining GPU Memory"
    ],
    "Memory_GiB": [
        weights_gib,
        actual_parameter_gib,
        model_allocation_gib,
        reserved_after / GiB,
        peak_memory / GiB,
        device_memory_delta,
        free_after / GiB
    ]
})

display(memory_report.round(4))

print("\n[1] Sizing Accuracy")

print(f"Estimation Error    : {estimation_error:.4f}%")
print(f"Allocation Overhead : {allocation_overhead:.4f} GiB")

print("\n[2] Remaining Capacity")

print(
    f"Model Allocation    : "
    f"{model_allocation_gib / (total_memory / GiB) * 100:.2f}%"
)

print(
    f"Available VRAM      : "
    f"{free_after / total_memory * 100:.2f}%"
)

memory_report.to_csv(
    output_dir / "model_memory_report.csv",
    index=False
)

print("\nMemory analysis completed.")

# %%
print("=" * 65)
print("TOKENIZATION ANALYSIS")
print("=" * 65)

# Enterprise infrastructure test samples
samples = {
    "Natural Language":
        "Explain how routing works.",

    "Cisco CLI":
        "show ip bgp summary",

    "IPv4 Address":
        "192.168.100.254/24",

    "BGP Configuration":
        """router bgp 65001
 neighbor 10.0.0.2 remote-as 65002
 network 192.168.10.0 mask 255.255.255.0""",

    "OpenStack Error":
        """NoValidHost: No valid host was found.
There are not enough hosts available.""",

    "Ansible":
        """- name: Configure VLAN
  cisco.ios.ios_vlans:
    config:
      - vlan_id: 100
        name: PRODUCTION
    state: merged"""
}

tokenization_results = []

for category, text in samples.items():

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    tokens = tokenizer.convert_ids_to_tokens(token_ids)

    kv_memory_kib = (
        len(token_ids) * kv_bytes_per_token / 1024
    )

    print(f"\n[{category}]")
    print("-" * 60)

    print(f"Input       : {text}")
    print(f"Characters  : {len(text)}")
    print(f"Tokens      : {len(token_ids)}")
    print(f"Token IDs   : {token_ids}")
    print(f"Token Pieces: {tokens}")
    print(f"KV Cache    : {kv_memory_kib:.2f} KiB")

    tokenization_results.append({
        "Category": category,
        "Characters": len(text),
        "Tokens": len(token_ids),
        "Chars_Per_Token": len(text) / len(token_ids),
        "KV_Cache_KiB": kv_memory_kib
    })

df_tokenization = pd.DataFrame(tokenization_results)

print("\n" + "=" * 65)
print("TOKENIZATION SUMMARY")
print("=" * 65)

display(df_tokenization.round(2))

df_tokenization.to_csv(
    output_dir / "tokenization_analysis.csv",
    index=False
)

# %%
print("=" * 65)
print("FIRST GPU-ACCELERATED LLM INFERENCE")
print("=" * 65)

# Define model behavior
system_prompt = """
You are a senior network infrastructure engineer
specializing in Cisco IOS, BGP and data center networking.

Analyze only the information provided.
Do not invent configuration details.
Provide concise and technically accurate recommendations.
"""

# Synthetic troubleshooting scenario
user_prompt = """
Two directly connected Cisco IOS routers cannot establish
an eBGP session.

Both interfaces are operational and IP connectivity
between the routers has been verified.

Router R1:

interface GigabitEthernet0/0
 ip address 10.0.0.1 255.255.255.252
 no shutdown

router bgp 65001
 neighbor 10.0.0.2 remote-as 65003

Router R2:

interface GigabitEthernet0/0
 ip address 10.0.0.2 255.255.255.252
 no shutdown

router bgp 65002
 neighbor 10.0.0.1 remote-as 65001

Please provide:

1. Root cause
2. Technical explanation
3. Corrective Cisco IOS configuration
4. Verification commands
"""

messages = [
    {
        "role": "system",
        "content": system_prompt
    },
    {
        "role": "user",
        "content": user_prompt
    }
]

# Apply model-specific chat template
prompt_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

# Convert text into GPU tensors
inputs = tokenizer(
    prompt_text,
    return_tensors="pt",
    add_special_tokens=False
).to(DEVICE)

input_token_count = inputs["input_ids"].shape[1]

print(f"\nInput tokens : {input_token_count}")
print(f"Device       : {inputs['input_ids'].device}")

print("\nGenerating response...\n")

# Capture initial GPU state
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

memory_before = torch.cuda.memory_allocated()

start_time = time.perf_counter()

# Generate response
with torch.inference_mode():

    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id
    )

torch.cuda.synchronize()

generation_time = time.perf_counter() - start_time

peak_inference_memory = torch.cuda.max_memory_allocated()

# Extract generated tokens only
generated_ids = outputs[0, input_token_count:]

output_token_count = len(generated_ids)

response = tokenizer.decode(
    generated_ids,
    skip_special_tokens=True
)

tokens_per_second = (
    output_token_count / generation_time
)

print("=" * 65)
print("MODEL RESPONSE")
print("=" * 65)

print(response)

print("\n" + "=" * 65)
print("INFERENCE PERFORMANCE")
print("=" * 65)

print(f"Input Tokens       : {input_token_count}")
print(f"Generated Tokens   : {output_token_count}")
print(f"Total Tokens       : {input_token_count + output_token_count}")
print(f"Generation Time    : {generation_time:.3f} seconds")
print(f"Generation Rate    : {tokens_per_second:.2f} tokens/s")

print(f"\nInitial VRAM       : {memory_before / GiB:.4f} GiB")
print(f"Peak VRAM          : {peak_inference_memory / GiB:.4f} GiB")

print(
    f"Inference Overhead : "
    f"{(peak_inference_memory - memory_before) / 1024**2:.2f} MiB"
)

# Save response
response_path = output_dir / "first_bgp_inference.txt"

response_path.write_text(
    response,
    encoding="utf-8"
)

# Save performance metrics
first_inference = pd.DataFrame([{
    "Model": MODEL_ID,
    "Input_Tokens": input_token_count,
    "Generated_Tokens": output_token_count,
    "Generation_Time_s": generation_time,
    "Tokens_Per_Second": tokens_per_second,
    "Peak_VRAM_GiB": peak_inference_memory / GiB
}])

first_inference.to_csv(
    output_dir / "first_inference_metrics.csv",
    index=False
)

print("\nInference completed successfully.")

# %%
# Preserve baseline results
baseline_response = response

baseline_metrics = {
    "Experiment": "Baseline",
    "Input_Tokens": input_token_count,
    "Generated_Tokens": output_token_count,
    "Generation_Time_s": generation_time,
    "Tokens_Per_Second": tokens_per_second,
    "Peak_VRAM_GiB": peak_inference_memory / GiB,
    "Accuracy_Score": 3
}

# Reusable inference function
def run_inference(
    system_message,
    user_message,
    experiment_name,
    max_tokens=512
):

    messages = [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    ).to(DEVICE)

    input_count = encoded["input_ids"].shape[1]

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    memory_initial = torch.cuda.memory_allocated()

    start = time.perf_counter()

    with torch.inference_mode():

        generated = model.generate(
            **encoded,
            max_new_tokens=max_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id
        )

    torch.cuda.synchronize()

    duration = time.perf_counter() - start

    peak_memory = torch.cuda.max_memory_allocated()

    new_tokens = generated[0, input_count:]

    output_count = len(new_tokens)

    answer = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    )

    metrics = {
        "Experiment": experiment_name,
        "Input_Tokens": input_count,
        "Generated_Tokens": output_count,
        "Generation_Time_s": duration,
        "Tokens_Per_Second": output_count / duration,
        "Peak_VRAM_GiB": peak_memory / GiB
    }

    print("=" * 65)
    print(experiment_name.upper())
    print("=" * 65)

    print(answer)

    print("\n" + "=" * 65)
    print("INFERENCE METRICS")
    print("=" * 65)

    print(f"Input Tokens      : {input_count}")
    print(f"Generated Tokens  : {output_count}")
    print(f"Duration          : {duration:.3f} seconds")
    print(f"Generation Rate   : {output_count / duration:.2f} tokens/s")
    print(f"Peak VRAM         : {peak_memory / GiB:.4f} GiB")

    print(
        f"Memory Overhead   : "
        f"{(peak_memory - memory_initial) / 1024**2:.2f} MiB"
    )

    print(f"Token Limit Reached: {output_count == max_tokens}")

    # Save generated response
    filename = experiment_name.lower().replace(" ", "_")

    (output_dir / f"{filename}.txt").write_text(
        answer,
        encoding="utf-8"
    )

    return answer, metrics


print("Inference function ready.")

# %%
structured_system_prompt = """
You are a senior Cisco network infrastructure engineer
specializing in BGP troubleshooting.

Your task is to diagnose the supplied configuration using
only the available evidence.

Follow this structured troubleshooting methodology.

1. CONFIGURATION INVENTORY

Extract the following information for each router:
- Router name
- Local IP address
- Local autonomous system number
- Neighbor IP address
- Configured remote autonomous system number

Present the extracted values in a table.

2. CONSISTENCY VALIDATION

For each BGP neighbor:
- Compare the configured remote AS against the actual
  local AS of the neighboring router.
- Identify any mismatch.
- Explicitly state which values are correct or incorrect.

3. ROOT CAUSE

Identify the exact router and configuration statement
responsible for the failure.

4. REMEDIATION

Provide only the configuration changes required to
resolve the identified issue.

Do not modify correctly configured routers.

5. VERIFICATION

Provide relevant Cisco IOS verification commands
and explain the expected outcome.

RULES:
- Preserve all numerical values from the original input.
- Do not invent missing information.
- Do not assume additional network failures.
- Ensure that the root cause and remediation agree.
- Keep the response concise.
"""

structured_response, structured_metrics = run_inference(
    system_message=structured_system_prompt,
    user_message=user_prompt,
    experiment_name="Structured Prompt"
)

# %%
structured_metrics["Accuracy_Score"] = 2

df_prompt_comparison = pd.DataFrame([
    baseline_metrics,
    structured_metrics
])

df_prompt_comparison["Accuracy_Percent"] = (
    df_prompt_comparison["Accuracy_Score"] * 10
)

display(df_prompt_comparison.round(3))

df_prompt_comparison.to_csv(
    output_dir / "prompt_engineering_comparison.csv",
    index=False
)

print("Prompt evaluation results saved successfully.")

# %%
import time
import torch
import numpy as np
import pandas as pd

from transformers.generation.streamers import BaseStreamer


class TokenTimingStreamer(BaseStreamer):

    def __init__(self):
        self.timestamps = []
        self.skip_prompt = True

    def put(self, value):

        # Ignore the initial input prompt
        if self.skip_prompt:
            self.skip_prompt = False
            return

        self.timestamps.append(time.perf_counter())

    def end(self):
        pass


print("Token timing streamer initialized successfully.")

print(f"Model: {MODEL_ID}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Precision: {model.dtype}")

# %%
@torch.inference_mode()
def benchmark_inference(input_length, output_length=128):

    # Synthetic enterprise networking workload
    base_text = """
    Cisco enterprise network infrastructure configuration.
    BGP EVPN VXLAN routing and switching architecture.
    OpenStack private cloud infrastructure.
    Kubernetes container orchestration and deployment.
    Network engineering troubleshooting and validation.
    """

    base_ids = tokenizer.encode(
        base_text,
        add_special_tokens=False
    )

    # Build an exact-length token sequence
    repetitions = input_length // len(base_ids) + 1

    token_ids = (
        base_ids * repetitions
    )[:input_length]

    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=DEVICE
    )

    attention_mask = torch.ones_like(input_ids)

    streamer = TokenTimingStreamer()

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    initial_memory = torch.cuda.memory_allocated()

    start = time.perf_counter()

    generated = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        min_new_tokens=output_length,
        max_new_tokens=output_length,
        do_sample=False,
        use_cache=True,
        streamer=streamer,
        pad_token_id=tokenizer.eos_token_id
    )

    torch.cuda.synchronize()

    end = time.perf_counter()

    peak_memory = torch.cuda.max_memory_allocated()

    generated_count = generated.shape[1] - input_length

    timestamps = streamer.timestamps

    assert len(timestamps) == generated_count
    assert generated_count == output_length

    # Time to first generated token
    ttft = timestamps[0] - start

    # Decode performance after the first token
    decode_duration = timestamps[-1] - timestamps[0]

    decode_tps = (
        generated_count - 1
    ) / decode_duration

    tpot_ms = (
        decode_duration / (generated_count - 1)
    ) * 1000

    total_duration = end - start

    inter_token_latency = np.diff(timestamps) * 1000

    result = {
        "Input_Tokens": input_length,
        "Output_Tokens": generated_count,
        "TTFT_ms": ttft * 1000,
        "TPOT_ms": tpot_ms,
        "P95_ITL_ms": np.percentile(
            inter_token_latency, 95
        ),
        "Decode_TPS": decode_tps,
        "Overall_TPS": generated_count / total_duration,
        "Total_Latency_s": total_duration,
        "Peak_VRAM_GiB": peak_memory / GiB,
        "Inference_Overhead_MiB": (
            peak_memory - initial_memory
        ) / 1024**2
    }

    return result


print("Inference benchmark engine ready.")

# %%
import random

INPUT_LENGTHS = [128, 512, 1024, 2048, 4096]

OUTPUT_LENGTH = 128
ITERATIONS = 3

benchmark_data = []

rng = random.Random(42)

print("=" * 75)
print("LLM INFERENCE PERFORMANCE BENCHMARK")
print("=" * 75)

print(f"Model            : {MODEL_ID}")
print(f"GPU              : {torch.cuda.get_device_name(0)}")
print(f"Output tokens    : {OUTPUT_LENGTH}")
print(f"Iterations       : {ITERATIONS}")
print(f"Total tests      : {len(INPUT_LENGTHS) * ITERATIONS}")

# Warm-up
print("\nRunning warm-up...")

benchmark_inference(128, 32)

print("Warm-up completed.")

benchmark_start = time.perf_counter()

for iteration in range(1, ITERATIONS + 1):

    lengths = INPUT_LENGTHS.copy()

    rng.shuffle(lengths)

    print(f"\nROUND {iteration}/{ITERATIONS}")
    print("-" * 75)

    for length in lengths:

        result = benchmark_inference(
            input_length=length,
            output_length=OUTPUT_LENGTH
        )

        result["Iteration"] = iteration

        benchmark_data.append(result)

        print(
            f"{length:5d} tokens | "
            f"TTFT: {result['TTFT_ms']:8.2f} ms | "
            f"TPS: {result['Decode_TPS']:6.2f} | "
            f"VRAM: {result['Peak_VRAM_GiB']:.3f} GiB"
        )

        # Incremental backup
        pd.DataFrame(benchmark_data).to_csv(
            output_dir / "inference_benchmark_raw.csv",
            index=False
        )

benchmark_duration = time.perf_counter() - benchmark_start

df_benchmark = pd.DataFrame(benchmark_data)

df_summary = (
    df_benchmark
    .groupby("Input_Tokens")
    .agg(
        Median_TTFT_ms=("TTFT_ms", "median"),
        Median_TPOT_ms=("TPOT_ms", "median"),
        Median_Decode_TPS=("Decode_TPS", "median"),
        Median_Overall_TPS=("Overall_TPS", "median"),
        Median_Latency_s=("Total_Latency_s", "median"),
        Peak_VRAM_GiB=("Peak_VRAM_GiB", "max"),
        Peak_Overhead_MiB=("Inference_Overhead_MiB", "max")
    )
)

print("\n" + "=" * 75)
print("INFERENCE BENCHMARK SUMMARY")
print("=" * 75)

display(df_summary.round(3))

df_summary.to_csv(
    output_dir / "inference_benchmark_summary.csv"
)

print(f"\nBenchmark duration: {benchmark_duration:.2f} seconds")
print("Benchmark completed successfully.")

# %%
import matplotlib.pyplot as plt
import numpy as np

NAVY = "#102A43"
BLUE = "#2563EB"
TEAL = "#089B8A"
ORANGE = "#EA8C32"
GREY = "#64748B"
GRID = "#E2E8F0"

x = np.arange(len(df_summary))

labels = [
    f"{int(n):,}"
    for n in df_summary.index
]

fig, axes = plt.subplots(
    3, 1,
    figsize=(13, 12),
    sharex=True
)

fig.suptitle(
    "LLM Inference Performance Analysis",
    fontsize=21,
    fontweight="bold",
    color=NAVY,
    x=0.10,
    ha="left"
)

# Chart 1 - Time to First Token
bars = axes[0].bar(
    x,
    df_summary["Median_TTFT_ms"],
    color=BLUE,
    width=0.55
)

axes[0].bar_label(
    bars,
    fmt="%.1f ms",
    padding=5,
    fontweight="bold",
    color=NAVY
)

axes[0].set_ylabel("Latency (ms)")

axes[0].set_ylim(
    0,
    df_summary["Median_TTFT_ms"].max() * 1.25
)

axes[0].set_title(
    "Time to First Token (TTFT)",
    loc="left",
    color=NAVY,
    fontweight="bold"
)

# Chart 2 - Token throughput
for column, name, color in [
    ("Median_Decode_TPS", "Decode throughput", TEAL),
    ("Median_Overall_TPS", "Overall throughput", BLUE)
]:

    axes[1].plot(
        x,
        df_summary[column],
        marker="o",
        markersize=8,
        linewidth=3,
        color=color,
        label=name
    )

axes[1].set_ylabel("Tokens per second")

axes[1].set_ylim(
    0,
    df_summary["Median_Decode_TPS"].max() * 1.35
)

axes[1].legend(
    frameon=False,
    loc="lower left",
    ncol=2
)

axes[1].set_title(
    "Token Generation Throughput",
    loc="left",
    color=NAVY,
    fontweight="bold"
)

# Chart 3 - Memory overhead
bars = axes[2].bar(
    x,
    df_summary["Peak_Overhead_MiB"],
    color=ORANGE,
    width=0.55
)

axes[2].bar_label(
    bars,
    fmt="%.1f MiB",
    padding=5,
    fontweight="bold",
    color=NAVY
)

axes[2].set_ylim(
    0,
    df_summary["Peak_Overhead_MiB"].max() * 1.25
)

axes[2].set_ylabel("Additional GPU Memory (MiB)")

axes[2].set_title(
    "Peak Inference Memory Overhead",
    loc="left",
    color=NAVY,
    fontweight="bold"
)

axes[2].set_xticks(x)
axes[2].set_xticklabels(labels)

axes[2].set_xlabel(
    "Input Sequence Length (tokens)",
    labelpad=12
)

for ax in axes:

    ax.grid(
        axis="y",
        color=GRID,
        linewidth=0.8
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.text(
    0.10,
    0.015,
    "Private AI Infrastructure Lab | Hassen Siad | "
    "Qwen2.5-Coder 3B • Tesla T4 • FP16 • Batch Size 1",
    fontsize=10,
    color=GREY
)

plt.tight_layout(rect=[0.04, 0.05, 1, 0.96])

for extension in ["png", "svg"]:

    fig.savefig(
        output_dir / f"02_inference_performance.{extension}",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

plt.show()

# %%
import torch
import gc
import pandas as pd

print("=" * 70)
print("KV CACHE MEMORY VALIDATION")
print("=" * 70)

KV_LENGTHS = [
    128,
    512,
    1024,
    2048,
    4096,
    8192
]

kv_results = []


@torch.inference_mode()
def measure_kv_cache(sequence_length):

    # Generate synthetic input tokens
    input_ids = torch.randint(
        low=100,
        high=10000,
        size=(1, sequence_length),
        device=DEVICE
    )

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    initial_memory = torch.cuda.memory_allocated()

    # Execute transformer backbone
    output = model.model(
        input_ids=input_ids,
        use_cache=True,
        return_dict=True
    )

    torch.cuda.synchronize()

    cache = output.past_key_values

    key_bytes = 0
    value_bytes = 0

    # Inspect cache tensors
    if hasattr(cache, "layers"):

        pairs = [
            (layer.keys, layer.values)
            for layer in cache.layers
        ]

    elif hasattr(cache, "key_cache"):

        pairs = list(
            zip(cache.key_cache, cache.value_cache)
        )

    else:

        pairs = [
            (layer[0], layer[1])
            for layer in cache
        ]

    for key, value in pairs:

        key_bytes += (
            key.numel() * key.element_size()
        )

        value_bytes += (
            value.numel() * value.element_size()
        )

    actual_bytes = key_bytes + value_bytes

    theoretical_bytes = (
        sequence_length * kv_bytes_per_token
    )

    error_percent = (
        abs(actual_bytes - theoretical_bytes)
        / theoretical_bytes
    ) * 100

    peak_memory = torch.cuda.max_memory_allocated()

    result = {
        "Context_Tokens": sequence_length,
        "Layers": len(pairs),
        "Key_MiB": key_bytes / 1024**2,
        "Value_MiB": value_bytes / 1024**2,
        "Theoretical_MiB": theoretical_bytes / 1024**2,
        "Measured_MiB": actual_bytes / 1024**2,
        "Error_Percent": error_percent,
        "Peak_Overhead_MiB": (
            peak_memory - initial_memory
        ) / 1024**2
    }

    return result


for length in KV_LENGTHS:

    result = measure_kv_cache(length)

    kv_results.append(result)

    print(
        f"{length:5d} tokens | "
        f"Theoretical: {result['Theoretical_MiB']:8.2f} MiB | "
        f"Measured: {result['Measured_MiB']:8.2f} MiB | "
        f"Error: {result['Error_Percent']:.4f}%"
    )

    gc.collect()
    torch.cuda.empty_cache()


df_kv = pd.DataFrame(kv_results)

print("\n" + "=" * 70)
print("KV CACHE VALIDATION SUMMARY")
print("=" * 70)

display(df_kv.round(4))

df_kv.to_csv(
    output_dir / "kv_cache_validation.csv",
    index=False
)

print("\nKV Cache validation completed.")

# %%
import shutil
import zipfile



archive = shutil.make_archive(
    "02_LLM_Deployment_and_Inference_Results",
    "zip",
    output_dir
)

print("=" * 65)
print("NOTEBOOK 02 - FINAL EXPORT")
print("=" * 65)

with zipfile.ZipFile(archive) as z:

    assert z.testzip() is None

    for item in z.namelist():
        print(f"✓ {item}")

    print(f"\nTotal files: {len(z.namelist())}")

print("\nArchive integrity verified.")

print(archive)
