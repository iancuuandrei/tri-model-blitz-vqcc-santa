# SPDX-License-Identifier: Apache-2.0
"""Exact commutation-order DP over 120 possible lane orders per batch of rank426."""
from refine import *
from audit import audit
import itertools
def variants(tree,maps):
    out=[]
    for j in range(15):
        a=np.arange(5*j,5*j+5);tt=tree[a]
        opt=[]
        for perm in itertools.permutations(range(5)):
            order=a[list(perm)]
            if any(not np.array_equal(tt[(tt==i).any(1)],tree[order][(tree[order]==i).any(1)]) for i in np.unique(tt)):continue
            checks={}
            if j in maps:
                r=maps[j];m=r['address_masks'];P=np.asarray(r['word_bit_masks'])[list(perm)].ravel()
                checks={np.packbits(np.bitwise_count((P&k).astype('u2'))&1).tobytes():
                        int(np.bitwise_xor.reduce([s for b,s in enumerate(m) if k>>b&1])) for k in range(1,1<<len(m))}
            opt.append((order.tolist(),checks))
            if not checks:break
        out.append(opt)
    return out
def common(c,d):
    count=len(set(c).intersection(d))
    return int(math.log2(count+1))
def optimize():
    params=load(files[1]);q=params['angle_words'];tree=params['tree_edges']
    meta=json.loads(Path('source426.json').read_text())
    assert sha(files[1])==meta['archive_sha256']
    maps={r['loader_index']:r for r in meta['relations']}
    opts=variants(tree,maps)
    states=[(0,[],{})]
    for j,options in enumerate(opts):
        fresh=[]
        for order,checks in options:
            best=max([(val+common(c,checks),-r) for r,(val,seq,c) in enumerate(states)])
            fresh.append((best[0],states[-best[1]][1]+order,checks))
        states=fresh
    sc,order,_=max(states,key=lambda v:v[0]);order=np.asarray(order)
    q1,q,w,t,o=start(1,order)
    plans=[]
    for j,r in maps.items():
        a=np.arange(5*j,5*j+5)
        plans.append(dict(idx=a.tolist(),P=np.asarray(r['word_bit_masks'])[order[a]-5*j],masks=r['address_masks'],k=len(r['address_masks'])))
    whole=np.vstack((q1,q));check(whole,plans,0)
    out,detail=audit(whole,False)
    assert 450-sum(out['delta'])==sc
    print("best",sc,out,flush=True)
    metadata=dict(plans=plans,src=1,rotation_order=order,order1=np.arange(76),order2=np.arange(1764),delta_checks=sc)
    store_screen('perm426',q,w,o,t,q1,metadata)
    return q,w,o,t,q1,metadata
if __name__=="__main__":optimize()