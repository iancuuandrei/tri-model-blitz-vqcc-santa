# SPDX-License-Identifier: Apache-2.0
"""Charge the fourth clean wire only after the second sign exists.
The row probe has real adders. A hypothetical free sign decoder is itemized."""
from core import *
from oracle import config
from prefix import states,anf,compact
from build import make
import json
from pathlib import Path
from collections import Counter
def donors():
 c,md=make(config('root'))
 out=[]
 k=0
 for stage,tgt,src,cin,cf,C,f,r in md['rows']:
    if stage not in ('BM','BM_TAIL'):continue
    cost=[]
    for amount in (C,C+1):
        a=Tape(36);a.tag('probe')
        used=set(tgt+src+[cin])
        bank=[x for x in range(36) if x not in used][:amount]
        a.free=bank[:2];a.extra=bank[2:];a.live=34
        plus(a,src,tgt,cin)
        cost.append(a.toffolis_exp(a.rev(a.ops)))
    assert cost[0]==r
    out.append(dict(stage=stage,t=13-k if stage=='BM' else 13-k,bank=C,old=r,with_one_donor=cost[1],eligible=k>=2))
    k+=1
 return out
def actual():
 # The highest three bits examined at the sign cut do not depend on
 # lower digits. Rebuild the legal state set from the actual arithmetic.
 from oracle import words
 truth=np.zeros(256,np.int8)
 keys=[]
 for j in range(0,3133452,65536):
    x=np.arange(j+1,min(j+65536,3133452)+1,dtype=np.int64)
    k,q,p,u,y,r=words(x,'root')
    idx=(q&127)*2+(y>>19&1)
    np.bitwise_or.at(truth,idx,(1<<(y>>20&1)).astype(np.int8))
 assert not np.any(truth==3)
 occupied=np.flatnonzero(truth)
 z=(truth[occupied]>>1)&1
 feats=[occupied>>i&1 for i in range(8)]
 form=anf(feats,z,8)
 assert form
 # Use clean inputs 0..7, and three local ancillas (including target).
 # Recursively materialize monomials with a dirty temporary if needed.
 def term(c,ins,t,dirty):
    if not ins:c.x(t);return
    if len(ins)==1:c.cx(ins[0],t);return
    if len(ins)==2:c.ccx(*ins,t);return
    if c.free:
        a,b=ins[:2]
        w=c.and_compute(a,b)
        term(c,[w]+ins[2:],t,dirty)
        c.and_erase(a,b,w);return
    assert dirty
    v=dirty[0]
    for _ in range(2):
        c.ccx(ins[0],ins[1],v)
        term(c,[v]+ins[2:],t,dirty[1:]+ins[:2])
 c=Tape(36);c.alloc(12);c.tag('restore')
 for m in form:term(c,list(m),8,[9,10,11,12])
 sim=K.Sim(len(occupied)*8,36,seed=57)
 sim.set_word(range(8),np.tile(occupied,8))
 sim.set_word(range(9,13),np.arange(sim.n)%16)
 old=sim.q.copy()
 sim.run(c.ops)
 old[8]^=np.tile(z,8).astype(bool)
 assert np.array_equal(sim.q,old) and not sim.sign.any()
 return dict(legal_keys=len(occupied),conflicts=int((truth==3).sum()),degree=max(map(len,form)),terms_by_degree=dict(Counter(map(len,form))),degree2_fits=anf(feats,z,2) is not None,measured_ANF_products=c.toffolis_exp(),formula=form)
if __name__=='__main__':
 costs=donors()
 doc=dict(rows=costs,full_domain=3133452,gross_available=sum(r['old']-r['with_one_donor'] for r in costs if r['eligible']),gross_all_C3=sum(r['old']-r['with_one_donor'] for r in costs if r['bank']==3),decoder=actual())
 print(doc,flush=True)
 (ROOT.parent/'receipts'/'workspace.json').write_text(json.dumps(doc,indent=2)+'\n')
