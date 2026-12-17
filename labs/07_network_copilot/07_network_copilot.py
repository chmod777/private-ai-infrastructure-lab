from IPython.display import display

# %%
from pathlib import Path
import json, csv, re, time, shutil, io
root=Path("copilot_"+time.strftime("%Y%m%d_%H%M%S"))
root.mkdir()
cases=[{'pair': 0, 'order': '12', 'fault': 'NONE', 'expected': None, 'prompt': 'Check these directly connected eBGP peers for a remote AS mismatch. At most one statement is wrong. Return only a JSON object with keys router and remote_as. router is the device requiring a change (R1 or R2), or NONE. remote_as is the required replacement integer, or null if no change is needed.\nR1 local AS 65001, neighbor R2 remote-as 65002\nR2 local AS 65002, neighbor R1 remote-as 65001'}, {'pair': 0, 'order': '21', 'fault': 'NONE', 'expected': None, 'prompt': 'Check these directly connected eBGP peers for a remote AS mismatch. At most one statement is wrong. Return only a JSON object with keys router and remote_as. router is the device requiring a change (R1 or R2), or NONE. remote_as is the required replacement integer, or null if no change is needed.\nR2 local AS 65002, neighbor R1 remote-as 65001\nR1 local AS 65001, neighbor R2 remote-as 65002'}, {'pair': 0, 'order': '12', 'fault': 'R1', 'expected': 65002, 'prompt': 'Check these directly connected eBGP peers for a remote AS mismatch. At most one statement is wrong. Return only a JSON object with keys router and remote_as. router is the device requiring a change (R1 or R2), or NONE. remote_as is the required replacement integer, or null if no change is needed.\nR1 local AS 65001, neighbor R2 remote-as 65123\nR2 local AS 65002, neighbor R1 remote-as 65001'}, {'pair': 0, 'order': '21', 'fault': 'R1', 'expected': 65002, 'prompt': 'Check these directly connected eBGP peers for a remote AS mismatch. At most one statement is wrong. Return only a JSON object with keys router and remote_as. router is the device requiring a change (R1 or R2), or NONE. remote_as is the required replacement integer, or null if no change is needed.\nR2 local AS 65002, neighbor R1 remote-as 65001\nR1 local AS 65001, neighbor R2 remote-as 65123'}, {'pair': 0, 'order': '12', 'fault': 'R2', 'expected': 65001, 'prompt': 'Check these directly connected eBGP peers for a remote AS mismatch. At most one statement is wrong. Return only a JSON object with keys router and remote_as. router is the device requiring a change (R1 or R2), or NONE. remote_as is the required replacement integer, or null if no change is needed.\nR1 local AS 65001, neighbor R2 remote-as 65002\nR2 local AS 65002, neighbor R1 remote-as 65234'}, {'pair': 0, 'order': '21', 'fault': 'R2', 'expected': 65001, 'prompt': 'Check these directly connected eBGP peers for a remote AS mismatch. At most one statement is wrong. Return only a JSON object with keys router and remote_as. router is the device requiring a change (R1 or R2), or NONE. remote_as is the required replacement integer, or null if no change is needed.\nR2 local AS 65002, neighbor R1 remote-as 65234\nR1 local AS 65001, neighbor R2 remote-as 65002'}, {'pair': 1, 'order': '12', 'fault': 'NONE', 'expected': None, 'prompt': 'Check these directly connected eBGP peers for a remote AS mismatch. At most one statement is wrong. Return only a JSON object with keys router and remote_as. router is the device requiring a change (R1 or R2), or NONE. remote_as is the required replacement integer, or null if no change is needed.\nR1 local AS 64518, neighbor R2 remote-as 64973\nR2 local AS 64973, neighbor R1 remote-as 64518'}, {'pair': 1, 'order': '21', 'fault': 'NONE', 'expected': None, 'prompt': 'Check these directly connected eBGP peers for a remote AS mismatch. At most one statement is wrong. Return only a JSON object with keys router and remote_as. router is the device requiring a change (R1 or R2), or NONE. remote_as is the required replacement integer, or null if no change is needed.\nR2 local AS 64973, neighbor R1 remote-as 64518\nR1 local AS 64518, neighbor R2 remote-as 64973'}, {'pair': 1, 'order': '12', 'fault': 'R1', 'expected': 64973, 'prompt': 'Check these directly connected eBGP peers for a remote AS mismatch. At most one statement is wrong. Return only a JSON object with keys router and remote_as. router is the device requiring a change (R1 or R2), or NONE. remote_as is the required replacement integer, or null if no change is needed.\nR1 local AS 64518, neighbor R2 remote-as 65123\nR2 local AS 64973, neighbor R1 remote-as 64518'}, {'pair': 1, 'order': '21', 'fault': 'R1', 'expected': 64973, 'prompt': 'Check these directly connected eBGP peers for a remote AS mismatch. At most one statement is wrong. Return only a JSON object with keys router and remote_as. router is the device requiring a change (R1 or R2), or NONE. remote_as is the required replacement integer, or null if no change is needed.\nR2 local AS 64973, neighbor R1 remote-as 64518\nR1 local AS 64518, neighbor R2 remote-as 65123'}, {'pair': 1, 'order': '12', 'fault': 'R2', 'expected': 64518, 'prompt': 'Check these directly connected eBGP peers for a remote AS mismatch. At most one statement is wrong. Return only a JSON object with keys router and remote_as. router is the device requiring a change (R1 or R2), or NONE. remote_as is the required replacement integer, or null if no change is needed.\nR1 local AS 64518, neighbor R2 remote-as 64973\nR2 local AS 64973, neighbor R1 remote-as 65234'}, {'pair': 1, 'order': '21', 'fault': 'R2', 'expected': 64518, 'prompt': 'Check these directly connected eBGP peers for a remote AS mismatch. At most one statement is wrong. Return only a JSON object with keys router and remote_as. router is the device requiring a change (R1 or R2), or NONE. remote_as is the required replacement integer, or null if no change is needed.\nR2 local AS 64973, neighbor R1 remote-as 65234\nR1 local AS 64518, neighbor R2 remote-as 64973'}]
def audit(a,remote1,b,remote2):
    if any(type(n)!=int or not 1<=n<=4294967294 for n in (a,remote1,b,remote2)) or a==b:
        raise ValueError("Use distinct local AS numbers and valid integer inputs.")
    return [(router,got,want) for router,got,want in
            [("R1",remote1,b),("R2",remote2,a)] if got!=want]
def report(*args):
    issues=audit(*args)
    return " | ".join(f"{r} expects {got}. Its peer uses {want}. Set remote AS to {want}." for r,got,want in issues) or "No AS mismatch. Verify live session state separately."
def parse(text):
    peers={k:(int(a),int(b)) for k,a,b in re.findall(r"(R[12]) local AS (\d+), neighbor R[12] remote-as (\d+)",text)}
    return (*peers["R1"],*peers["R2"])
def decision(values):
    issues=audit(*values)
    if len(issues)>1: raise ValueError("Multiple faults outside scoring scope")
    return dict(router=issues[0][0],remote_as=issues[0][2]) if issues else dict(router="NONE",remote_as=None)
checks=[]
for i,c in enumerate(cases):
    values=parse(c["prompt"])
    expected=dict(router=c["fault"],remote_as=c["expected"])
    assert decision(values)==expected
    checks.append(dict(id=f"C{i+1:02}",**expected,explanation=report(*values)))
assert len(checks)==12
(root/"rule_checks.json").write_text(json.dumps(checks,indent=2))
print("Verified 12 synthetic cases including reversed presentation order.")
print(report(65001,65003,65002,65001))


# %%
import ipywidgets as w
from IPython.display import display
fields=[w.IntText(description=k,value=v) for k,v in zip(["R1 local","R1 remote","R2 local","R2 remote"],[65001,65003,65002,65001])]
button=w.Button(description="Check peering",button_style="info")
panel=w.Output()
def inspect_peers(_):
    with panel:
        panel.clear_output()
        try: print(report(*(f.value for f in fields)))
        except ValueError as e: print(e)
button.on_click(inspect_peers)
display(w.VBox(fields+[button,panel]))
inspect_peers(None)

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

def second_opinion(values):
    a,x,b,y=values
    verdict=decision(values)
    question=cases[0]["prompt"].splitlines()[0]+f"\nR1 local AS {a}, neighbor R2 remote-as {x}\nR2 local AS {b}, neighbor R1 remote-as {y}"
    prompt=tok.apply_chat_template([dict(role="user",content=question)],tokenize=False,add_generation_prompt=True)
    inputs=tok(prompt,return_tensors="pt",add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        out=m.generate(**inputs,max_new_tokens=96,**options)
    answer=tok.decode(out[0,inputs.input_ids.size(1):],skip_special_tokens=True)
    try: agrees=json.loads(answer.strip())==verdict
    except ValueError: agrees=False
    return dict(verified=report(*values),model_answer=answer,exact_json_match=agrees)
demo=second_opinion((65001,65003,65002,65001))
print(demo)
(root/"demo.json").write_text(json.dumps(demo,indent=2))
ask=w.Button(description="Local 7B opinion")
def opinion(_):
    with panel:
        panel.clear_output()
        try: print(second_opinion(tuple(f.value for f in fields)))
        except ValueError as e: print(e)
ask.on_click(opinion)
display(ask)

# %%

print("Load measurements available:",(root/"load_summary.csv").exists())
print(shutil.make_archive(str(root),"zip",root))
