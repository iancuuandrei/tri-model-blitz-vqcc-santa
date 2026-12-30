# SPDX-License-Identifier: Apache-2.0
# Modified for signed phase selectors on 29 December 2026.
# Modified for the December 2026 VQCC inverse square root research release.
"""Check all exceptional dispatches, all dyadic boundaries and high phase predicates."""
from core import K,ROOT
from build import make,sha
from oracle import config,words
from numeric import reference,frontend
from router import observable
from exception import offset,targets_D
import numpy as np
import json
def check(folder):
    f=ROOT/folder
    cfg=config("root")
    c,doc=make(cfg)
    assert K.kmx_text(c,list(range(22))).encode("ascii")==(f/"parent.kmx").read_bytes()
    x=np.array(sorted(set(range(1,256))|{j+i for i in range(-2,3) for j in [4**a for a in range(4,11)]}|{3133452,698,1910}),np.int64)
    k,q,p,u,y,r=words(x,'root')
    old,oq,op=frontend(x)
    w=observable(y,k)
    assert np.array_equal((w>>33)&1,((x<=7)|((x>=16)&(x<=63))).astype(np.int64))
    assert np.array_equal((w>>34)&1,((x>=4)&(x<=15)).astype(np.int64))
    assert not np.any(w>>35)
    target,tol=reference(x)
    theta=(w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)
    theta+=np.uint64(cfg['bias']%(1<<64))
    for i,d in enumerate(cfg['delta']):
        theta+=(((w>>i)&1)*d).astype(np.uint64)
    err=(theta-target).view(np.int64)
    assert np.all(np.abs(err)<tol)
    for seed in range(8):
        s=K.Sim(len(x),36,seed=seed)
        s.set_word(range(22),x)
        start=s.q.copy()
        s.run(c.ops)
        assert np.array_equal(s.q,start)
        assert np.array_equal(s.ang+(s.sign.astype(np.uint64)<<63),theta)
    rows=[]
    for j in range(len(x)):
        rows.append(dict(x=int(x[j]),raw_scale=int(old[j]),dispatch=int(k[j]),initial_root=int(oq[j]),
                         raw_quotient=int(op[j]),root_after_recode=int(q[j]),quotient_after_recode=int(p[j]),
                         numerator_adjustment=int(u[j]),main_word=int(y[j]),phase_word=int(w[j]),
                         offset_eighths=int(offset(x)[j]),error=int(err[j]),margin=int(tol[j]-abs(err[j]))))
    report=dict(kmb_sha256=sha(f/'invsqrt.kmb'),parent_sha256=sha(f/'parent.kmx'),
                targets=targets_D(),phase11_rows=x[(k==9)&(((w^(y<<k))>>11)&1!=0)].tolist(),edge_count=len(x),
                outcome_seeds=list(range(8)),rows=rows)
    (f/"edges.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(rows[:3],indent=2))
if __name__=='__main__':check('output')
