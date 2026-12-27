from synth_m7_all_progs import synth_min_and_1out,verify_prog
import json
from pathlib import Path
p=Path('m7_progs')
t=json.loads((p/'main_specs.json').read_text())['y3_xor_y4_pre15']
care={int(k):int(v) for k,v in t['care'].items()}
pr=synth_min_and_1out(6,care,max_k=3,conf_limit=240000)
if pr is not None:
    verify_prog(pr,6,care)
    pr['inputs']=t['inputs']
print(pr,pr==json.loads((p/'y3_xor_y4_pre15.prog.json').read_text()),flush=True)
