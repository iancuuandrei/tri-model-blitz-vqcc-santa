# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Count products on the final text independently of compiler stage metadata.

Each HMR writes a new independent measurement bit. A classical bit may be inverted or cleared under a guard.
Enumerate each guard over its local Boolean support, including stack guards.
"""
from pathlib import Path
from collections import Counter
import json,sys,hashlib,math,itertools
from fractions import Fraction
def count(path):
    stack=[];prev={};cost=Counter();phase=Counter();alloc=set()
    levels=Counter()
    def keys(x):
        return {x[1]} if x[0]=='v' else keys(x[1])|keys(x[2])
    def ev(x,env):
        if x[0]=='inv':return not ev(x[1],env)
        return env[x[1]] if x[0]=='v' else (ev(x[1],env) and not ev(x[2],env))
    def prob(gs):
        if not gs:return Fraction(1)
        support=sorted(set.union(*(keys(g) for g in gs)))
        assert len(support)<=12
        hits=0
        for seq in itertools.product((0,1),repeat=len(support)):
            env=dict(zip(support,seq))
            hits+=all(ev(g,env) for g in gs)
        return Fraction(hits,1<<len(support))
    for ln in path.read_text().splitlines():
        toks=ln.split()
        if 'if' in toks:
            assert toks[-2]=='if'
            active=[prev[toks[-1]]]
            toks=toks[:-2]
        else:active=[]
        op=toks[0]
        if op=='HMR':
            assert not active and toks[-1] not in prev
            prev[toks[-1]]=('v',toks[-1])
        elif op=='BIT_INVERT':
            q=toks[-1]
            assert not stack and not active
            prev[q]=('inv',prev[q],prev[q])
        elif op=='PUSH_CONDITION':
            assert active;stack.extend(active)
        elif op=='POP_CONDITION':
            assert stack and not active;stack.pop()
        elif op=='BIT_STORE0':
            assert not stack and len(active)==1
            t=toks[1]
            prev[t]=('blk',prev[t],active[0])
        elif op in ('CCX','CCZ','CSWAP'):
            p=prob(stack+active)
            cost[p]+=1;levels[op]+=p
        elif op=='Z_POW':
            assert not stack and not active
            half=Fraction(toks[-1])
            if half.denominator<=2:phase['clifford']+=1
            elif half.denominator==4:phase['direct_t']+=1
            else:
                phase['arbitrary']+=1
                alloc.add(int(toks[1][1:]))
        else:
            assert op in ('X','CX','CZ','Z','NEG','SWAP','APPEND_TO_REGISTER','REGISTER'),op
    assert not stack
    return dict(measurements=len(prev),products_by_probability={str(k):n for k,n in cost.items()},
                static=sum(cost.values()),expected=float(sum(p*n for p,n in cost.items())),
                products_by_kind={k:float(n) for k,n in levels.items()},phases=dict(phase),
                arbitrary_wires=sorted(alloc))
def main(folder):
    folder=Path(folder)
    path=folder/'invsqrt.kmx'
    data=count(path)
    measured=json.loads((folder/'domain.json').read_text())
    stages=json.loads((folder/'stages.json').read_text())
    data['kmx_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    data['kmb_sha256']=hashlib.sha256((folder/'invsqrt.kmb').read_bytes()).hexdigest()
    assert data['kmx_sha256']==measured['kmx_sha256']
    assert data['kmb_sha256']==stages['kmb_sha256']
    assert data['expected']==stages['expected_toffolis']
    assert data['arbitrary_wires']==stages['arbitrary_phase_wires']
    r=data['phases']['arbitrary']
    eps=math.pi*measured['margin']/2**64/r
    c=r*(0.56*math.log2(1/eps)+5.3)/4
    score=measured['qubits']*(data['expected']+c+data['phases']['direct_t']/4)
    assert abs(score-stages['expected_score'])<1e-8
    data.update(analytical_score=score,rotation_equivalents=c,
                more_toffolis_to_60000=(score-60000)/36,
                more_toffolis_to_58597=(score-58597.44)/36)
    print(json.dumps(data,indent=2))
    (folder/'cost_proof.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'output')
