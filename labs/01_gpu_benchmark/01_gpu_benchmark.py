from IPython.display import display

# %%
import subprocess
subprocess.run(["bash","-c",'\necho "========================================"\necho " Infrastructure Discovery"\necho "========================================"\n\necho -e "\\n[1] Operating System"\ncat /etc/os-release\n\necho -e "\\n[2] CPU Architecture"\nlscpu\n\necho -e "\\n[3] Memory"\nfree -h\n\necho -e "\\n[4] Storage"\ndf -h /\n\necho -e "\\n[5] GPU Information"\nnvidia-smi\n\necho -e "\\n[6] CUDA Toolkit"\nnvcc --version\n\necho -e "\\n[7] Python Version"\npython --version'],check=True)

# %%
import torch
assert torch.cuda.is_available()
print(torch.__version__,torch.version.cuda,torch.cuda.get_device_properties(0))
def validate():
    torch.manual_seed(42)
    a,b=[torch.randn(4096,4096).cuda() for _ in range(2)]
    ref=a@b
    err=torch.linalg.vector_norm(ref-(a.half()@b.half()).float())/torch.linalg.vector_norm(ref)
    print("Relative FP16 error",err.item())
    assert err.item()<.01
validate()
torch.cuda.empty_cache()

# %%
import torch
import time
import pandas as pd
import numpy as np
import gc

# Benchmark configuration
MATRIX_SIZES = [512, 1024, 2048, 4096, 8192]
WARMUP = 3
ITERATIONS = 10

torch.manual_seed(42)

results = []

print("=" * 65)
print("PRIVATE AI INFRASTRUCTURE LAB")
print("CPU vs GPU Performance Benchmark")
print("=" * 65)

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"CPU threads: {torch.get_num_threads()}")
print(f"Warm-up iterations: {WARMUP}")
print(f"Measured iterations: {ITERATIONS}")


def benchmark_matmul(a, b, device, dtype):

    # Prepare input and output tensors
    a = a.to(device=device, dtype=dtype)
    b = b.to(device=device, dtype=dtype)
    output = torch.empty_like(a)

    timings = []

    # Warm-up
    for _ in range(WARMUP):
        torch.mm(a, b, out=output)

    if device == "cuda":
        torch.cuda.synchronize()

    # Measured iterations
    for _ in range(ITERATIONS):

        start = time.perf_counter()

        torch.mm(a, b, out=output)

        if device == "cuda":
            torch.cuda.synchronize()

        end = time.perf_counter()

        timings.append((end - start) * 1000)

    assert torch.isfinite(output).all().item()

    median_ms = np.median(timings)

    # Matrix multiplication operation count
    n = a.shape[0]
    operations = 2 * n**3

    tflops = operations / (median_ms / 1000) / 1e12

    return {
        "Median_ms": median_ms,
        "Min_ms": min(timings),
        "Max_ms": max(timings),
        "TFLOPS": tflops
    }


configurations = [
    ("CPU FP32", "cpu", torch.float32),
    ("GPU FP32", "cuda", torch.float32),
    ("GPU FP16", "cuda", torch.float16)
]


for size in MATRIX_SIZES:

    print(f"\nBenchmarking {size} x {size}")
    print("-" * 65)

    # Use the same input values across configurations
    a = torch.randn(size, size)
    b = torch.randn(size, size)

    for name, device, dtype in configurations:

        metrics = benchmark_matmul(a, b, device, dtype)

        results.append({
            "Matrix_Size": size,
            "Configuration": name,
            **metrics
        })

        print(
            f"{name:<12} | "
            f"{metrics['Median_ms']:>10.3f} ms | "
            f"{metrics['TFLOPS']:>8.3f} TFLOPS"
        )

    del a, b

    gc.collect()
    torch.cuda.empty_cache()


# Convert results to DataFrame
df = pd.DataFrame(results)

# Compute speedup against CPU baseline
cpu_baseline = (
    df[df["Configuration"] == "CPU FP32"]
    .set_index("Matrix_Size")["Median_ms"]
)

df["Speedup"] = (
    df["Matrix_Size"].map(cpu_baseline)
    / df["Median_ms"]
)

print("\n" + "=" * 65)
print("BENCHMARK RESULTS")
print("=" * 65)

display(df.round(4))

# Export benchmark results
df.to_csv(
    "cpu_gpu_benchmark.csv",
    index=False
)

print("\nResults exported to cpu_gpu_benchmark.csv")

# %%
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path
import shutil
output_dir=Path("benchmark_results")
output_dir.mkdir(exist_ok=True)
shutil.copy2("cpu_gpu_benchmark.csv",output_dir)
NAVY,BLUE,TEAL,GREY="#102A43","#2563EB","#089B8A","#64748B"
colors=dict(zip(["CPU FP32","GPU FP32","GPU FP16"],[GREY,BLUE,TEAL]))
markers=dict(zip(colors,["o","s","D"]))
sizes=sorted(df.Matrix_Size.unique())
x=np.arange(len(sizes))
def format_chart(ax,title,ylabel):
    ax.set(title=title,ylabel=ylabel,xlabel="Square dimension")
    ax.set_xticks(x,labels=sizes)
    ax.legend()
def save_chart(fig,filename):
    for ext in ["png","svg"]:fig.savefig(output_dir/f"{filename}.{ext}",bbox_inches="tight")
    plt.show()

# %%
fig, ax = plt.subplots()

for config in colors:

    subset = df[
        df["Configuration"] == config
    ].sort_values("Matrix_Size")

    ax.plot(
        x,
        subset["Median_ms"],
        label=config,
        color=colors[config],
        marker=markers[config],
        linewidth=2.8,
        markersize=8
    )

ax.set_yscale("log")

ax.set_ylim(0.03, 100000)

ax.yaxis.set_major_formatter(
    ticker.FuncFormatter(lambda y, _: f"{y:,.2f}".rstrip("0").rstrip("."))
)

format_chart(
    ax,
    "Matrix Multiplication — Execution Latency",
    "Median latency (ms, logarithmic scale)"
)

save_chart(fig, "01_execution_latency")

# %%
fig, ax = plt.subplots()

for config in colors:

    subset = df[
        df["Configuration"] == config
    ].sort_values("Matrix_Size")

    ax.plot(
        x,
        subset["TFLOPS"],
        label=config,
        color=colors[config],
        marker=markers[config],
        linewidth=2.8,
        markersize=8
    )

    if config == "GPU FP16":

        for i, value in enumerate(subset["TFLOPS"]):

            ax.annotate(
                f"{value:.2f}",
                (x[i], value),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                fontsize=11,
                fontweight="bold",
                color=TEAL
            )

ax.set_ylim(0, df["TFLOPS"].max() * 1.35)

format_chart(
    ax,
    "Computational Throughput — CPU vs GPU",
    "Throughput (TFLOPS)"
)

save_chart(fig, "02_computational_throughput")

# %%
fig, ax = plt.subplots()

width = 0.34

for index, config in enumerate(["GPU FP32", "GPU FP16"]):

    subset = df[
        df["Configuration"] == config
    ].sort_values("Matrix_Size")

    positions = x + (index - 0.5) * width

    bars = ax.bar(
        positions,
        subset["Speedup"],
        width=width,
        label=config,
        color=colors[config]
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:.1f}×"
            for value in subset["Speedup"]
        ],
        padding=5,
        fontsize=10,
        fontweight="bold",
        color=NAVY
    )

ax.set_ylim(0, df["Speedup"].max() * 1.25)

format_chart(
    ax,
    "GPU Acceleration vs Single-Thread CPU FP32",
    "Speedup factor (×)"
)

save_chart(fig, "03_gpu_acceleration")

# %%
import subprocess
subprocess.run(["bash","-c",'\necho "======================================================"\necho " GPU HARDWARE TELEMETRY"\necho "======================================================"\n\necho ""\necho "[1] GPU Identification"\n\nnvidia-smi --query-gpu=name,driver_version,pstate \\\n--format=csv\n\necho ""\necho "[2] GPU Clock Frequencies"\n\nnvidia-smi --query-gpu=clocks.current.graphics,clocks.current.sm,clocks.current.memory,clocks.max.graphics,clocks.max.sm,clocks.max.memory \\\n--format=csv\n\necho ""\necho "[3] Power Management"\n\nnvidia-smi --query-gpu=power.draw,power.limit,power.default_limit \\\n--format=csv\n\necho ""\necho "[4] Thermal Information"\n\nnvidia-smi --query-gpu=temperature.gpu \\\n--format=csv\n\necho ""\necho "[5] GPU Utilization"\n\nnvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.free \\\n--format=csv\n\necho ""\necho "[6] Performance and Clock Event Reasons"\n\nnvidia-smi -q -d PERFORMANCE\n\necho ""\necho "[7] PCI Express Information"\n\nnvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max \\\n--format=csv'],check=True)

# %%
import torch
import subprocess
import threading
import time
import random
import re
import numpy as np
import pandas as pd

from pathlib import Path

assert torch.cuda.is_available()

# Experiment configuration
SIZES = [2048, 3072, 4096, 5120, 6144, 7168, 8192]
ROUNDS = 3
TEST_DURATION = 3
SAMPLE_INTERVAL = 0.2
WARMUP = 5

torch.manual_seed(42)
rng = random.Random(42)

output_dir = Path("benchmark_results")
output_dir.mkdir(exist_ok=True)

benchmark_results = []
telemetry_results = []

print("=" * 65)
print("PRIVATE AI INFRASTRUCTURE LAB")
print("GPU Performance Investigation")
print("=" * 65)

print(f"GPU: {torch.cuda.get_device_name(0)}")


# Read cumulative GPU clock event counters
def read_counters():

    output = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "-q", "-d", "PERFORMANCE"],
        text=True
    )

    counters = {}

    for name in [
        "SW Power Capping",
        "SW Thermal Slowdown",
        "HW Thermal Slowdown"
    ]:

        match = re.search(
            rf"{re.escape(name)}\s*:\s*(\d+)\s*us",
            output
        )

        counters[name] = (
            int(match.group(1)) if match else np.nan
        )

    return counters


# Background GPU telemetry collector
def collect_telemetry(stop_event, samples, size, trial, start):

    fields = (
        "temperature.gpu,"
        "power.draw,"
        "clocks.current.sm,"
        "clocks.current.memory,"
        "utilization.gpu,"
        "memory.used"
    )

    while not stop_event.is_set():

        sample_start = time.perf_counter()

        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i", "0",
                    f"--query-gpu={fields}",
                    "--format=csv,noheader,nounits"
                ],
                text=True,
                timeout=3
            )

            values = pd.to_numeric(
                output.strip().split(","),
                errors="coerce"
            )

            if len(values) == 6:

                samples.append({
                    "Round": trial,
                    "Matrix_Size": size,
                    "Elapsed_s": time.perf_counter() - start,
                    "Temperature_C": values[0],
                    "Power_W": values[1],
                    "SM_Clock_MHz": values[2],
                    "Memory_Clock_MHz": values[3],
                    "GPU_Utilization_pct": values[4],
                    "VRAM_MiB": values[5]
                })

        except (subprocess.SubprocessError, OSError) as error:
            print(f"Telemetry warning: {error}")

        elapsed = time.perf_counter() - sample_start

        stop_event.wait(max(0, SAMPLE_INTERVAL - elapsed))


# Sustained GPU benchmark
def benchmark_gpu(size, trial):

    a = torch.randn(
        size, size,
        device="cuda",
        dtype=torch.float16
    )

    b = torch.randn_like(a)
    out = torch.empty_like(a)

    # Warm-up
    for _ in range(WARMUP):
        torch.mm(a, b, out=out)

    torch.cuda.synchronize()

    timings = []
    samples = []

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    stop_event = threading.Event()

    counters_before = read_counters()

    start = time.perf_counter()

    monitor = threading.Thread(
        target=collect_telemetry,
        args=(stop_event, samples, size, trial, start),
        daemon=True
    )

    monitor.start()

    try:

        while time.perf_counter() - start < TEST_DURATION:

            start_event.record()

            torch.mm(a, b, out=out)

            end_event.record()
            end_event.synchronize()

            timings.append(
                start_event.elapsed_time(end_event)
            )

    finally:

        stop_event.set()
        monitor.join()

    counters_after = read_counters()

    assert torch.isfinite(out).all().item()

    telemetry_results.extend(samples)

    median_ms = np.median(timings)

    tflops = (2 * size**3) / (median_ms * 1e9)

    def sample_stat(metric, operation):

        values = [
            row[metric] for row in samples
            if np.isfinite(row[metric])
        ]

        return operation(values) if values else np.nan

    def counter_delta(name):

        delta = counters_after[name] - counters_before[name]

        return delta / 1000 if delta >= 0 else np.nan

    result = {
        "Round": trial,
        "Matrix_Size": size,
        "Iterations": len(timings),
        "Median_ms": median_ms,
        "P95_ms": np.percentile(timings, 95),
        "TFLOPS": tflops,
        "Avg_Power_W": sample_stat("Power_W", np.mean),
        "Max_Power_W": sample_stat("Power_W", np.max),
        "Max_Temp_C": sample_stat("Temperature_C", np.max),
        "Avg_SM_MHz": sample_stat("SM_Clock_MHz", np.mean),
        "Avg_GPU_pct": sample_stat("GPU_Utilization_pct", np.mean),
        "Power_Cap_ms": counter_delta("SW Power Capping"),
        "SW_Thermal_ms": counter_delta("SW Thermal Slowdown"),
        "HW_Thermal_ms": counter_delta("HW Thermal Slowdown"),
        "Telemetry_Samples": len(samples)
    }

    return result


# Execute randomized benchmark rounds
for trial in range(1, ROUNDS + 1):

    test_sizes = SIZES.copy()
    rng.shuffle(test_sizes)

    print(f"\nROUND {trial}/{ROUNDS}")
    print("-" * 75)

    for size in test_sizes:

        result = benchmark_gpu(size, trial)

        benchmark_results.append(result)

        print(
            f"{size:5d} | "
            f"{result['TFLOPS']:6.2f} TFLOPS | "
            f"{result['Avg_Power_W']:5.1f} W | "
            f"{result['Max_Temp_C']:4.0f} °C | "
            f"{result['Avg_SM_MHz']:5.0f} MHz | "
            f"Power cap: {result['Power_Cap_ms']:.1f} ms"
        )


# Create DataFrames
df_investigation = pd.DataFrame(benchmark_results)
df_telemetry = pd.DataFrame(telemetry_results)

# Aggregate benchmark rounds
summary = df_investigation.groupby("Matrix_Size").agg(
    Median_TFLOPS=("TFLOPS", "median"),
    Min_TFLOPS=("TFLOPS", "min"),
    Max_TFLOPS=("TFLOPS", "max"),
    Avg_Power_W=("Avg_Power_W", "mean"),
    Max_Power_W=("Max_Power_W", "max"),
    Max_Temp_C=("Max_Temp_C", "max"),
    Avg_SM_MHz=("Avg_SM_MHz", "mean"),
    Avg_GPU_pct=("Avg_GPU_pct", "mean"),
    Power_Cap_ms=("Power_Cap_ms", lambda s: s.sum(min_count=1)),
    SW_Thermal_ms=("SW_Thermal_ms", lambda s: s.sum(min_count=1)),
    HW_Thermal_ms=("HW_Thermal_ms", lambda s: s.sum(min_count=1))
)

print("\n" + "=" * 65)
print("GPU INVESTIGATION SUMMARY")
print("=" * 65)

display(summary.round(2))

# Export results
df_investigation.to_csv(
    output_dir / "gpu_investigation.csv",
    index=False
)

df_telemetry.to_csv(
    output_dir / "gpu_telemetry.csv",
    index=False
)

summary.to_csv(
    output_dir / "gpu_investigation_summary.csv"
)

torch.cuda.empty_cache()

print("\nInvestigation completed successfully.")

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathlib import Path

output_dir = Path("benchmark_results")

data = pd.read_csv(
    output_dir / "gpu_investigation_summary.csv"
)

NAVY = "#102A43"
BLUE = "#2563EB"
TEAL = "#089B8A"
ORANGE = "#EA8C32"
GREY = "#64748B"
GRID = "#E2E8F0"

x = np.arange(len(data))

fig, axes = plt.subplots(
    3, 1,
    figsize=(13, 11),
    sharex=True
)

fig.suptitle(
    "Sustained GPU Performance Analysis",
    fontsize=20,
    fontweight="bold",
    color=NAVY,
    x=0.10,
    ha="left"
)

# Computational throughput
axes[0].plot(
    x,
    data["Median_TFLOPS"],
    color=TEAL,
    marker="o",
    linewidth=3,
    markersize=8
)

axes[0].fill_between(
    x,
    data["Min_TFLOPS"],
    data["Max_TFLOPS"],
    color=TEAL,
    alpha=0.15,
    label="Min–Max range"
)

axes[0].set_ylabel("TFLOPS")
axes[0].set_ylim(0, 27)

axes[0].set_title(
    "FP16 Computational Throughput",
    loc="left",
    color=NAVY,
    fontweight="bold"
)

axes[0].legend(frameon=False, loc="lower left")

for i, value in enumerate(data["Median_TFLOPS"]):

    axes[0].annotate(
        f"{value:.2f}",
        (i, value),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        color=TEAL,
        fontweight="bold"
    )


# SM clock frequency
bars = axes[1].bar(
    x,
    data["Avg_SM_MHz"],
    color=BLUE,
    width=0.55
)

axes[1].bar_label(
    bars,
    fmt="%.0f",
    padding=4,
    color=NAVY
)

axes[1].set_ylabel("Frequency (MHz)")
axes[1].set_ylim(0, 850)

axes[1].set_title(
    "Average Streaming Multiprocessor Clock",
    loc="left",
    color=NAVY,
    fontweight="bold"
)


# Power capping duration
bars = axes[2].bar(
    x,
    data["Power_Cap_ms"] / 1000,
    color=ORANGE,
    width=0.55
)

axes[2].bar_label(
    bars,
    fmt="%.2f s",
    padding=4,
    color=NAVY
)

axes[2].set_ylabel("Duration (seconds)")
axes[2].set_ylim(0, 11)

axes[2].set_title(
    "Cumulative Software Power Capping Duration",
    loc="left",
    color=NAVY,
    fontweight="bold"
)

axes[2].set_xticks(x)

axes[2].set_xticklabels(
    [f"{int(n):,}" for n in data["Matrix_Size"]]
)

axes[2].set_xlabel(
    "Square matrix dimension (N × N)",
    labelpad=12
)


# Common formatting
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
    "Private AI Infrastructure Lab  |  Hassen Siad  |  "
    "NVIDIA Tesla T4  •  FP16  •  3 randomized rounds",
    fontsize=10,
    color=GREY
)

plt.tight_layout(rect=[0.04, 0.05, 1, 0.96])

for extension in ["png", "svg"]:

    plt.savefig(
        output_dir / f"04_sustained_gpu_performance.{extension}",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

plt.show()

# %%
import shutil

archive=shutil.make_archive("benchmark_results","zip","benchmark_results")
print(archive)
