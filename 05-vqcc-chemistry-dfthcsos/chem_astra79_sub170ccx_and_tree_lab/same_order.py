"""Check shared-order costs, including actual trellis chains and #74 controls."""
from chains import *
from costing import pricing
def exact_suffix(case,r):
    a=np.load(f'tests/{case}_tree_max_followers_r{r}.npz')
    e,q=a['tree_edges'],a['angle_words']
    n=len(q)
    M=16
    G=high_label((n+15)//16,5)
    w=plant(q,e,G[np.arange(n)//16]);assert not np.any((w^q)&63)
    prev=np.zeros((n,5),'u1')
    out=[]
    for k in range(15):
        cur=w[:,k*5:k*5+5]
        rec=compile_one((prev,cur,G,np.zeros_like(cur,bool)),16,use_dead=False)
        if k>=2:assert rec['m']==30-r
        rec.update(case=case,r=r,k=k)
        out.append(rec);prev=cur
    return out
def local_order():
    # Keep exactly the same projected consecutive source words and masks
    # as in the local m14 prototype across all interior followers.
    rows=[]
    for n in [1219,1346,1473]:
        q=np.load('inputs/R11B_ref.npz')
        e=q['tree_edges'];src=q['angle_words'][:n]
        for J in [5,6]:
            order=np.load(f'circuits/quad_{n}_{J}_14_order.npy')
            g=high_label((n+15)//16,J)
            W=plant(src[order],e,g[np.arange(n)//16])
            for k in range(1,75//J):
                prev=W[:,(k-1)*J:k*J];cur=W[:,k*J:(k+1)*J]
                d=(payload(prev)^payload(cur))&((1<<14)-1)
                # The first 14 bits are shared with the source, remaining
                # bits stay constant from the first planted batch onward.
                if k==1:last=prev
                target=words(payload(last)^d,J,g[np.arange(n)//16])
                rec=compile_one((last,target,g,np.zeros_like(target,bool)),16,use_dead=False)
                rec.update(k=k);rows.append(rec);last=target
            recent=rows[-(75//J-1):]
            assert recent[(13 if J==5 else 11)-1]['writes']<=84
            print('same order',n,J,[x['ccx'] for x in recent],flush=True)
            csvsave('results/shared_order.csv',rows)
if __name__=='__main__':
    t=time.perf_counter()
    local_order()
    rows=[]
    for r in [6,8,10]:
        z=exact_suffix('R11B',r)
        rows+=z;csvsave('results/full_trellis.csv',rows)
        print('trellis 1473',r,sum(x['ccx'] for x in z),[x['ccx'] for x in z],flush=True)
    rows=[]
    for m in [14,16,18,20,22]:
        z=chain(1840,5,m,32)
        rows+=z;csvsave('results/chain_alt.csv',rows)
        print('B28 J5 M32',m,sum(x['ccx'] for x in z),flush=True)
    save('results/same_run.json',dict(peak_rss=check(),seconds=time.perf_counter()-t))
