# SPDX-License-Identifier: Apache-2.0
"""Price the planted deltas by real plan synthesis even when the chemistry fails.
Do not place failed numerical experiments in the qualified archive."""
from reduced import *
from gauges import ranks
def price(name,requested):
    src=Path(name+'.npz')
    d=dict(np.load(src))
    w=d['angle_words'].copy()
    root=Path(name+'_compiled');root.mkdir(exist_ok=True)
    rep=[];rank=ranks(w)
    source=np.load('guarded.npz')['angle_words']
    def delta(t,k):return t[:,5*k:5*k+5]^(t[:,5*k-5:k*5] if k else 0)
    for k in requested:
        path=root/f'angle_k_{k}.plan'
        if k in (0,1,5,7,11) and np.array_equal(delta(source,k),delta(w,k)):
            path.write_bytes((Path('exact')/path.name).read_bytes())
            r=dict(k=k,ccx=sum(s.startswith('s ') for s in path.read_text().splitlines()),unchanged=True)
        else:
            try:r=build_reduced(k,None,root,829,w,None)
            except (ValueError,RuntimeError) as ex:r=dict(k=k,failed=str(ex))
        print(k,rank[k],r.get('ccx'),flush=True)
        rep.append(dict(**r,rank=rank[k]))
        (root/'report.json').write_text(json.dumps(rep,indent=2)+'\n')
    return rep
if __name__=='__main__':price(sys.argv[1],list(map(int,sys.argv[2:])) or range(15))
