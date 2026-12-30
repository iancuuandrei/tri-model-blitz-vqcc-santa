# SPDX-License-Identifier: Apache-2.0
"""Fixed quadratic-place primitives. Earlier sources are hash-checked and read-only."""
from pathlib import Path
import sys,importlib.util
ROOT12=Path(__file__).resolve().parents[1]
R11=ROOT12.parent/'free_width_arch_11'
sys.path.insert(0,str(R11/'chair'))
from fold import *
from dual_solver17 import *
from pair import cadd
from chart import ops as linear_ops
def member(tag):
    data=read(R11/'COUNCIL.json')[tag]
    p=R11/tag/'check.py'
    assert data['replayed'] and digest(p)==data['script_sha256']
    assert digest(p.with_name('receipt.json'))==data['receipt_sha256']
    spec=importlib.util.spec_from_file_location('dqi_'+tag,p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
mp=member('max_place')
def finish12(k,v,p):
    assert not p['build'] and p['net_saving'] is None and p['new_score'] is None
    if '--fast' in sys.argv:return
    q=ROOT12/'receipts'/(k+'.json')
    doc=dict(VERIFIED=v,PROJECTED=p)
    if '--replay' in sys.argv:assert read(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',k,digest(q),flush=True)

def suffix(s):
    f=blank(s+1,1);f[-1]=1
    B=mp.const('grid',f,False,False)
    C=blank(s,1);C[0]=1
    seen=[]
    for m in range(s,0,-1):
        a,b=map(int,mp.qdigit(C)[:,0])
        assert a or b
        seen.append((m,int(B[-1,0]),a,b,int(B[0,0])))
        if m==1:break
        q=mp.ext(mp.reciprocal(C[:2]),B[:2])
        r=B[2:].copy()
        mp.tails(q,q,C,r,blank(2*m-3,1),False,False,Counter())
        B,C=C,r
    return seen

def search():
    data={s:suffix(s) for s in range(1,18)}
    # Test C0 + u*C1 + Bm + v*(B0 + [X^m mod Q]_0 * Bm).
    for v in range(4096):
        bad=set();clash=False
        for s,trace in data.items():
            for m,k,a,b,l in trace[1:]:
                val=a^k^M.mul(v,l^M.mul(data[m][0][-1],k))
                if b:bad.add(M.div(val,b))
                elif not val:clash=True;break
            if clash:break
        if not clash:
            u=next(t for t in range(4096) if t not in bad)
            return data,u,v
    raise AssertionError('no simple single-word test')

if __name__=='__main__':
    data,u,v=search();print('TEST',u,v,'lengths',sum(len(a) for a in data.values()))
    print('TRACE',data[17])
