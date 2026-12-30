# SPDX-License-Identifier: Apache-2.0
"""Launch CPU-only proofs as soon as the independently fitted arms publish their receipts."""
from queue96 import *
import re
def run_pipeline():
    items=re.findall("'([A-Za-z0-9]+)/[0-9]+/[0-9]+/[0-9]+/(?:full|short)'",(D/'arms96.ps1').read_text())
    assert len(items)==len(set(items)) and len(items)>=15
    done=set();start=time.monotonic()
    while len(done)<len(items):
        eligible=[]
        for arm in items:
            if arm in done:continue
            base=D/'arms'/arm
            r=base/'report.json'
            if not r.exists() or time.time()-r.stat().st_mtime<1.:continue
            v=json.loads((base/'result.cpu.json').read_text())
            done.add(arm)
            print('record',arm,v['passes'],v['official']['error_1']*1000,v['official']['error_2']*1000,flush=True)
            if v['passes'] and not (base/'proof.json').exists():eligible.append(arm)
        if eligible:proof('arms','fast',eligible,3)
        if len(done)<len(items):
            if time.monotonic()-start>7200:raise RuntimeError('missing arms '+str(set(items)-done))
            time.sleep(10)
if __name__=='__main__':run_pipeline()

