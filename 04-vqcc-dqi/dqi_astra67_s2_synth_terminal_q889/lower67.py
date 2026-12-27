# SPDX-License-Identifier: Apache-2.0
"""Run the #55 terminal-return postpasses on a local quantum-only view.
This does not read or write any KMB or KMX files.
"""
import json,inspect,sys,re
from pathlib import Path
import tempfile
def analyze(c, folder, label):
    import retain,andmerge,rankmerge
    if label!='terminal_return':
        return
    base=Path(__file__).resolve().parent
    original=inspect.getsource(retain.scan)
    old='for q in regq: h[q] = rnd(64)'
    assert original.count(old)==1
    exec(compile(original.replace(old,'for i in range(889): h["q"+str(i)] = rnd(64)'),'<unknown input at stage boundary>','exec'),vars(retain))
    with tempfile.TemporaryDirectory(dir=base/'src/tmp') as temp:
        t=Path(temp)
        raw,mid,last=[t/f'{name}.view' for name in ('raw','retained','merged')]
        with raw.open('w')as f:
            for j in range(840):print(f'APPEND_TO_REGISTER q{j} r0',file=f)
            tot=0
            for line in str(c).splitlines():
                if not line: continue
                op=line.split()[0]
                if op in ('PUSH_CONDITION','POP_CONDITION') or ' q' in line:
                    f.write(re.sub(r'\bb\d+\b','b0',line)+'\n')
                    if op in ('CCX','CCZ','CSWAP'):tot+=1
        assert tot==c.operation_statistics().num_toffoli_like
        occ,idle,n=retain.scan(raw,retain.read_registers(raw))
        repl,extra,st=retain.plan(occ,idle,97519,n_lines=n,extra=[],max_hops=8)
        retain.rewrite(raw,mid,repl,extra)
        chosen,cen=andmerge.plan(mid)
        removed=andmerge.apply(mid,chosen,last)
        edits,cr=rankmerge.plan(last)
        assert edits==rankmerge.plan(last,seed=550889)[0]
        rank=cr.get('toffolis_removed',0)
        data=dict(raw=tot,retain=st,merged=removed,merge_census=cen,rank=rank,
                  residual=tot-st['toffolis_saved']-removed-rank)
        print('postpass',data,flush=True)
        (folder/'post.json').write_text(json.dumps(data,indent=2)+'\n')
