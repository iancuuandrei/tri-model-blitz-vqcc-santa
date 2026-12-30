# SPDX-License-Identifier: Apache-2.0
"""Isolated CUDA-hidden continuous checkpoint replay, original FCIDUMP parsed once per trajectory."""
from evaluate95 import *
import gc
def check(root,count):
    checkenv()
    raw=Raw();raw.dual()
    del raw.target
    v=ref.load_reference(ref.check_fcidump())
    seen=set()
    while len(seen)<count:
        done=(root/'finished.txt').exists()
        for line in (root/'events.jsonl').read_text().splitlines():
            if not line.endswith('}'):continue
            r=json.loads(line)
            if r['tag']!='checkpoint' or r['folder'] in seen:continue
            p=root/r['folder']
            assert digest(p/'state.json')==r['state_sha256']
            evaluate(p,raw,v)
            rec=json.loads((p/'cpu.json').read_text());rec['reference_reparsed']=True
            savejson(p/'cpu.json',rec)
            seen.add(r['folder'])
            gc.collect()
        if done:break
        time.sleep(2.)
    assert len(seen)==count
    print('readback complete',len(seen),cpu_info(),flush=True)
if __name__=='__main__':check(HERE/'runs'/sys.argv[1],int(sys.argv[2]))
