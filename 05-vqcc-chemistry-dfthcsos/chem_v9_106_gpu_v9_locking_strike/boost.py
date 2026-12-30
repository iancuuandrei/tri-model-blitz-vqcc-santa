# SPDX-License-Identifier: Apache-2.0
"""Spend spare physical error on normalization with explicit exact
one-body rematching and gap retraction. Operate on fixed tables only."""
from lm_engine import *
def boost(src,tag,mode,limit=4):
    import recover as re
    import coupled as co
    from table import export,audit,strict
    path=ROOT/'checks'/src
    with np.load(path) as a:
        q,e,w=a['angle_words'],a['tree_edges'],a['W']
        o=a['H2_I']-w.sum(1)
    x=re.rawmodel(e)
    compressed=mode=='coded'
    bound=.01998 if compressed or len(w)==24 else .01995
    orig=re.screen(x,q,e,w,o)
    step=0
    best=float('inf')
    prev=None
    count=0
    names=[]
    # Continue with increasing Lambda penalty. Restrict the coefficient
    # updates if the first trial crosses the physical gate.
    state=w,o
    for j in range(limit):
        eta=(3.5e-6 if not compressed else 2.8e-6)*1.8**j
        if mode=='miss':eta=1.1e-5*1.7**j
        w,o,st=co.fit(x,q,*state,360,38.,eta,bound-.000077)
        m=re.screen(x,q,e,w,o)
        ok=strict(len(w),m,compressed)
        target=tag+str(j)
        dest=export(target,q,e,w,o)
        log('norm',tag=target,source=src,**m,passed=ok,**st)
        names.append(dict(file=dest.name,sha256=sha(dest),pass_gate=ok,metrics=m))
        if mode=='miss' and m['lambda_eff']<=46.98:break
        if mode!='miss' and not ok:
            # Search the segment in factor space with a fresh exact
            # retraction at every trial. No change of angle or tree.
            lo,hi=0.,1.
            base=state
            for _ in range(10):
                a=.5*(lo+hi)
                wc=(1.-a)*base[0]+a*w
                oc=(1.-a)*base[1]+a*o
                y=co.tensor(co.decode(q[N:],e),wc)
                wc,oc=co.gap_retract(x,y,wc,oc)
                mc=re.screen(x,q,e,wc,oc)
                if strict(len(w),mc,compressed):
                    lo=a;prev=wc,oc,mc
                else:hi=a
            if prev:
                wc,oc,mc=prev
                dest=export(tag+'edge',q,e,wc,oc)
                log('norm_edge',tag=dest.name,source=src,**mc,passed=True)
                names.append(dict(file=dest.name,sha256=sha(dest),pass_gate=True,metrics=mc))
            break
        state=w,o
        if ok and m['lambda_eff']<46.912:break
    save(ROOT/'checks'/f'{tag}.json',dict(trials=names,rank=audit(q)))
def main():
    os.environ['COUPLED_GPU']='1'
    for arg in sys.argv[1:]:
        src,name,mode=arg.split(',')
        boost(src,name,mode)
        flush()
if __name__=='__main__':
    start()
    try:main()
    finally:finish()
