from IPython.display import display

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
root = Path("accuracy_rag_"+time.strftime("%Y%m%d_%H%M%S"))
root.mkdir()
repo = "Qwen/Qwen2.5-Coder-3B-Instruct"
rev = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
env = dict(model=repo, revision=rev, gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
           python=sys.version, torch=torch.__version__, transformers=transformers.__version__,
           accelerate=accelerate.__version__, bitsandbytes=bnb.__version__)
print(env)
(root/"environment.json").write_text(json.dumps(env,indent=2))
from huggingface_hub import model_info
models = {"3B":(repo,rev),"7B":("Qwen/Qwen2.5-Coder-7B-Instruct","c03e6d358207e414f1eca0bb1891e29f1db0e242")}
env.pop("model")
env.pop("revision")
env["checkpoints"]={}
torch.manual_seed(42)


# %%
import re
cases=[]
for i,(a,b) in enumerate([(65001,65002),(64518,64973)]):
    for fault in ["NONE","R1","R2"]:
        for order in ["12","21"]:
            blocks={"1":f"R1 local AS {a}, neighbor R2 remote-as {b if fault!='R1' else 65123}",
                    "2":f"R2 local AS {b}, neighbor R1 remote-as {a if fault!='R2' else 65234}"}
            prompt = """Check these directly connected eBGP peers for a remote AS mismatch. At most one statement is wrong. Return only a JSON object with keys router and remote_as. router is the device requiring a change (R1 or R2), or NONE. remote_as is the required replacement integer, or null if no change is needed.
""" + "\n".join(blocks[k] for k in order)
            cases.append(dict(pair=i,order=order,fault=fault,expected={"R1":b,"R2":a,"NONE":None}[fault],prompt=prompt))

def grade(case,answer):
    raw=re.sub(r"^```(?:json)?\s*|\s*```$","",answer.strip()).strip()
    try:
        obj=json.loads(raw)
    except ValueError:
        obj={}
    valid=(isinstance(obj,dict) and set(obj)=={"router","remote_as"} and obj["router"] in ("R1","R2","NONE") and (obj["remote_as"] is None or type(obj["remote_as"]) is int))
    return dict(valid=valid,passed=valid and obj["router"]==case["fault"] and obj["remote_as"]==case["expected"],
                predicted=obj["router"] if valid else "INVALID")
assert len(cases)==12
for case in cases:
    assert grade(case,json.dumps(dict(router=case["fault"],remote_as=case["expected"])))["passed"]
    assert not grade(case,"unknown")["valid"]
assert not grade(cases[2],'{"router":"R2","remote_as":65002}')["passed"]
(root/"cases.json").write_text(json.dumps(cases,indent=2))
rows, errors=[],{}

def jobs():
    for case in cases:yield case,"Base",case["prompt"],"",0


# %%
def run(mode):
    repo_id,version=models[mode]
    version=version or model_info(repo_id).sha
    env["checkpoints"][mode]=[repo_id,version]
    (root/"environment.json").write_text(json.dumps(env,indent=2))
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
    for case,arm,text,doc,score in jobs():
        prompt=tok.apply_chat_template([dict(role="user",content=text)],tokenize=False,add_generation_prompt=True)
        inputs=tok(prompt,return_tensors="pt",add_special_tokens=False).to("cuda")
        torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.inference_mode():
            result=m.generate(**inputs,max_new_tokens=96,**options)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        answer=tok.decode(result[0,inputs.input_ids.size(1):],skip_special_tokens=True)
        row=dict(model=mode,arm=arm,document=doc,similarity=score,input_tokens=inputs.input_ids.size(1),output_tokens=result.size(1)-inputs.input_ids.size(1),generation_s=elapsed,**case,answer=answer,**grade(case,answer))
        rows.append(row)
        print(mode,arm,case["pair"],case["order"],case["fault"],row["passed"])
        pd.DataFrame(rows).to_csv(root/"decisions.csv",index=False)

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
if rows:display(pd.DataFrame(rows).groupby("model").passed.agg(["sum","count"]))

print(shutil.make_archive(str(root),"zip",root))
