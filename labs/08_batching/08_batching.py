from IPython.display import display

# %%
from pathlib import Path
import json, csv, re, time, shutil, io
root=Path("copilot_"+time.strftime("%Y%m%d_%H%M%S"))
root.mkdir()


# %%
import sys, subprocess, importlib.util, gc, time, json, shutil
from pathlib import Path
import torch, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display
assert torch.cuda.is_available(), "Select a GPU runtime in Colab."
if importlib.util.find_spec("bitsandbytes") is None:
    subprocess.check_call([sys.executable,"-m","pip","install","--only-binary=:all:","--no-deps","bitsandbytes==0.51.0"])
import bitsandbytes as bnb, transformers, accelerate
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.generation.streamers import BaseStreamer
from huggingface_hub import snapshot_download
repo="Qwen/Qwen2.5-Coder-7B-Instruct"
rev="c03e6d358207e414f1eca0bb1891e29f1db0e242"
env=dict(model=repo,revision=rev,gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,bnb=bnb.__version__,transformers=transformers.__version__)
(root/"environment.json").write_text(json.dumps(env,indent=2))
print(env)
mode="7B"
repo_id,version=repo,rev
path=snapshot_download(repo_id,revision=version,allow_patterns=["*.safetensors","*.json","*.txt","*.jinja"])
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
options=dict(do_sample=False,use_cache=True,pad_token_id=tok.eos_token_id)
cfg={}
cfg["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.float16)
before = torch.cuda.memory_allocated()
m = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,device_map={"":0},
    dtype=torch.float16,use_safetensors=True,**cfg).eval()
assert all(p.is_cuda for p in m.parameters())
kind = bnb.nn.Linear4bit
layers = sum(isinstance(l,kind) for l in m.modules())
assert layers>0, "Quantized layers missing"



# %%
import random
rng=random.Random(42)
torch.manual_seed(42)
ids=torch.randint(100,10000,(8,512),device="cuda")
mask=torch.ones_like(ids)
@torch.inference_mode()
def measure(n,policy,length=64):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    times=[]
    step=n if policy=="Batch" else 1
    for i in range(0,n,step):
        out=m.generate(input_ids=ids[i:i+step],attention_mask=mask[i:i+step],min_new_tokens=length,max_new_tokens=length,**options)
        torch.cuda.synchronize()
        assert tuple(out.shape)==(step,512+length)
        times.extend([time.perf_counter()-start]*step)
        del out
    return dict(policy=policy,n=n,last_s=times[-1],mean_completion_s=sum(times)/n,
                aggregate_tps=n*length/times[-1],peak_GiB=torch.cuda.max_memory_allocated()/2**30)
rows=[]
for n in [1,2,4,8]:
    measure(n,"Batch",4)
for trial in range(3):
    jobs=[(n,"Batch") for n in [1,2,4,8]]+[(4,"Serial")]
    rng.shuffle(jobs)
    for n,policy in jobs:
        row=dict(trial=trial+1,**measure(n,policy))
        rows.append(row)
        print(row)
        pd.DataFrame(rows).to_csv(root/"load_trials.csv",index=False)
summary=pd.DataFrame(rows).drop(columns="trial").groupby(["policy","n"]).median()
display(summary.round(3))
summary.to_csv(root/"load_summary.csv")
batch=summary.loc["Batch"]
fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
for ax,col,title,color in zip(axes,["aggregate_tps","last_s"],["Aggregate output (tokens/s)","Last completion (s)"],["#089B8A","#102A43"]):
    bars=ax.bar(batch.index.astype(str),batch[col],color=color)
    ax.bar_label(bars,fmt="%.2f")
    ax.set_ylim(0,1.2*batch[col].max())
    ax.set(xlabel="Batch size",title=title)
fig.suptitle("Qwen 7B NF4 · 512 input / 64 output · median of three trials")
for ext in ["png","svg"]: fig.savefig(root/("load."+ext),dpi=200)
plt.show()

# %%

print("Load measurements available:",(root/"load_summary.csv").exists())
print(shutil.make_archive(str(root),"zip",root))
