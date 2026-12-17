from IPython.display import display

# %%
import sys, subprocess, importlib.util, gc, time, json, shutil
from pathlib import Path
import torch, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display
assert torch.cuda.is_available(), "Select a GPU runtime in Colab."
if importlib.util.find_spec("bitsandbytes") is None:
    subprocess.check_call([sys.executable,"-m","pip","install","--only-binary=:all:","--no-deps","bitsandbytes"])
import bitsandbytes as bnb, transformers, accelerate
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.generation.streamers import BaseStreamer
from huggingface_hub import snapshot_download
root = Path("multi_model_"+time.strftime("%Y%m%d_%H%M%S"))
root.mkdir()
repo = "Qwen/Qwen2.5-Coder-3B-Instruct"
rev = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
env = dict(model=repo, revision=rev, gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
           python=sys.version, torch=torch.__version__, transformers=transformers.__version__,
           accelerate=accelerate.__version__, bitsandbytes=bnb.__version__)
print(env)
(root/"environment.json").write_text(json.dumps(env,indent=2))
from huggingface_hub import model_info
models = {"3B":(repo,rev),"7B":("Qwen/Qwen2.5-Coder-7B-Instruct",None)}
env.pop("model")
env.pop("revision")
env["checkpoints"]={}
torch.manual_seed(42)


# %%
G = 1024**3  # Bytes per GiB
class Timer(BaseStreamer):
    def __init__(self):
        self.times = []
        self.first = True
    def put(self, value):
        if self.first:
            self.first = False
        else:
            self.times.append(time.perf_counter())
    def end(self):
        pass

case = """Two directly connected Cisco IOS routers have verified IP reachability but eBGP is down.
R1 address 10.0.0.1/30
router bgp 65001
 neighbor 10.0.0.2 remote-as 65003
R2 address 10.0.0.2/30
router bgp 65002
 neighbor 10.0.0.1 remote-as 65001
Identify the root cause, explain it, give only necessary changes and verification commands."""
cases={"R1_fault":case,"healthy":case.replace("but eBGP is down","and the BGP state is unknown").replace("65003","65002").replace("Identify the root cause, explain it, give only necessary changes and verification commands.","Check for an AS mismatch. Recommend changes only if required. Give verification commands."),"R2_fault":case.replace("65003","65002").replace("remote-as 65001","remote-as 65004")}
(root/"cases.json").write_text(json.dumps(cases,indent=2))
rows, errors = [], {}

@torch.inference_mode()
def trial(m, n, ids, options):
    clock = Timer()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                     min_new_tokens=n,max_new_tokens=n,streamer=clock,**options)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    t = clock.times
    assert len(t)==n and out.size(1)==512+n
    return dict(ttft_ms=1000*(t[0]-start), decode_tps=(n-1)/(t[-1]-t[0]),
                latency_s=elapsed,peak_GiB=torch.cuda.max_memory_allocated()/G)

# %%
def run(mode):
    repo_id,version=models[mode]
    version=version or model_info(repo_id).sha
    env["checkpoints"][mode]=[repo_id,version]
    (root/"environment.json").write_text(json.dumps(env,indent=2))
    path=snapshot_download(repo_id,revision=version,allow_patterns=["*.safetensors","*.json","*.txt","*.jinja"])
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    options=dict(do_sample=False,use_cache=True,pad_token_id=tok.eos_token_id)
    base = tok.encode("Cisco enterprise network infrastructure configuration. BGP EVPN VXLAN routing and switching architecture. OpenStack private cloud infrastructure. Kubernetes container orchestration and deployment. Network engineering troubleshooting and validation. ", add_special_tokens=False)
    ids = torch.tensor([(base*512)[:512]],device="cuda")
    cfg={}
    cfg["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.float16)
    before = torch.cuda.memory_allocated()
    m = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,device_map={"":0},
        dtype=torch.float16,use_safetensors=True,**cfg).eval()
    assert all(p.is_cuda for p in m.parameters())
    kind = bnb.nn.Linear4bit
    layers = sum(isinstance(l,kind) for l in m.modules())
    assert layers>0, "Quantized layers missing"
    trial(m,32,ids,options)
    resident = (torch.cuda.memory_allocated()-before)/G
    for i in range(5):
        row = dict(mode=mode,trial=i+1,resident_GiB=resident,quantized_layers=layers,**trial(m,128,ids,options))
        rows.append(row)
        print(row)
        pd.DataFrame(rows).to_csv(root/"trials.csv",index=False)
    for name,text in cases.items():
        prompt=tok.apply_chat_template([dict(role="user",content=text)],tokenize=False,add_generation_prompt=True)
        inputs=tok(prompt,return_tensors="pt",add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            ans=m.generate(**inputs,max_new_tokens=512,**options)[0,inputs.input_ids.size(1):]
        answer=tok.decode(ans,skip_special_tokens=True)
        (root/f"{mode}_{name}.txt").write_text(answer)
        print(mode,name,"Output tokens",len(ans),answer)

for mode in models:
    gc.collect()
    torch.cuda.empty_cache()
    print("Loading",mode)
    try:
        run(mode)
    except Exception as exc:
        errors[mode]=str(exc)
        print(mode,"failed:",exc)
        (root/"errors.json").write_text(json.dumps(errors,indent=2))
    finally:
        gc.collect()
        torch.cuda.empty_cache()

# %%
print(f"Completed trials: {len(rows)}/10 | Errors: {errors}")
valid = [r for r in rows if r["mode"] not in errors]
if valid:
    table = pd.DataFrame(valid).groupby("mode",sort=False).agg(
        resident_GiB=("resident_GiB","median"),peak_GiB=("peak_GiB","max"),
        ttft_ms=("ttft_ms","median"),decode_tps=("decode_tps","median"),latency_s=("latency_s","median"))
    display(table.round(3))
    table.to_csv(root/"summary.csv")
    pd.DataFrame([dict(model=m,case=k,passed="",evidence="") for m in table.index for k in cases]).to_csv(root/"manual_review.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    fig.suptitle("Qwen2.5-Coder NF4 · "+env["gpu"]+" · 512 in / 128 out",color="#102A43",weight="bold")
    for ax,key,title in zip(axes,["resident_GiB","ttft_ms","decode_tps"],["Resident memory (GiB)","First token (ms)","Decode (tokens/s)"]):
        bars=ax.bar(table.index,table[key],color=[{"3B":"#2563EB","7B":"#089B8A"}[i] for i in table.index])
        ax.bar_label(bars,fmt="%.2f",padding=3)
        ax.set_ylim(0,table[key].max()*1.23)
        ax.set_title(title)
        ax.spines[["right","top"]].set_visible(False)
    for ext in ["png","svg"]:
        fig.savefig(root/("comparison."+ext),dpi=220,bbox_inches="tight")
    plt.show()
else:
    print("No completed modes. Inspect errors.json.")

archive=shutil.make_archive(str(root),"zip",root)
print(archive)
print(archive)
