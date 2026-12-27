# SPDX-License-Identifier: Apache-2.0
"""Regenerate the original compiler with an instrumented allocator and exact stage traces."""
from pathlib import Path
from rev import Circuit,idx
import build
import json,hashlib
class Witness(Circuit):
    def __init__(self,Q,smart):
        self.audit=[]
        self.rows=[]
        self.allocations={}
        super().__init__(Q,smart)
    def take(self,n):
        v=super().take(n)
        if hasattr(self,'layers'):
            self.audit.append([len(self.layers),self.mark,'take',[idx(x) for x in v],self.Q-len(self.free)])
        return v
    def drop(self,v):
        super().drop(v)
        self.audit.append([len(self.layers),self.mark,'drop',[idx(x) for x in v],self.Q-len(self.free)])
    def add(self,A,B,cin=0,neg=0):
        pos=len(self.layers)
        available=len(self.free)
        super().add(A,B,cin,neg)
        fwd,undo=0,0
        for label,f,r in self.layers[pos:]:
            fwd+=sum(g in ('CCX','CSWAP') for g,u,m in f.ops)
            w=1
            for g,u,m in r.ops:
                if g=='PUSH_CONDITION':w=.5
                if g=='POP_CONDITION':w=1
                undo+=w*(g in ('CCX','CSWAP'))
        self.rows.append(dict(layer=pos,stage=self.mark,available=available,target=[idx(v) for v in B],forward=fwd,undo=undo,operand_masks=A,neg=neg,cin=cin))
def footprint(c):
    gates=list(c.seq())
    edges=[[] for i in range(c.Q)]
    last=[None]*c.Q
    state='entry'
    for k,(label,side,(g,v,m)) in enumerate(gates):
        state=side+' '+label
        for q in v:
            if last[q]!=state:
                edges[q].append([state,k,k]);last[q]=state
            else:edges[q][-1][2]=k
            if g=='HMR':last[q]=None
    return edges
def main():
    old=build.Circuit
    build.Circuit=Witness
    c=build.reflect(Q=51,h=25,g=4,fold=True,smart=True)
    build.Circuit=old
    stats=c.stats()
    assert stats['Q']==51 and stats['toffoli']==1511
    d=dict(stats=stats,rows=c.rows,allocator=c.audit,qubit_touches=footprint(c),
           source_sha256={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ('build.py','rev.py')})
    Path('prototype.json').write_text(json.dumps(d,indent=2))
    print(stats)
    from fuse import make
    kw=json.loads(Path('config.json').read_text())
    m=make(**kw)
    f=json.loads(Path('invsqrt.json').read_text())['fit']
    m.dump('check.kmx',f['angles'])
    assert Path('check.kmx').read_bytes()==Path('invsqrt.kmx').read_bytes()
    Path('wires.json').write_text(json.dumps(dict(stats=m.stats(),qubit_touches=footprint(m)),indent=2))
    print('Identical regenerated Q47 KMX',m.stats()['ops'])
if __name__=='__main__':main()
