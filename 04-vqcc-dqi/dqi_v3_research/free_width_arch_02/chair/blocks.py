# SPDX-License-Identifier: Apache-2.0
"""Fixed degree partitions. Truncated prefix steps and one high product per
block. Word arithmetic with explicitly counted, overlapping operands."""
from base import *
from sweep import unpack,join,push,degree_code,reverse
from window import affine
from direct import locator
from functools import cache
def paths(src):
    hist=collections.Counter()
    for pos,s in pieces(src,4096):
        _,_,mask,_=locator(s)
        # Rows have at most 36 Boolean positions. These labels are used by
        # the classical cost screen only, never by the block implementation.
        labels=np.sum(mask*(1<<np.arange(36,dtype=np.int64))[:,None],axis=0)
        vals,counts=np.unique(labels,return_counts=True)
        for v,c in zip(vals,counts):
            cut=tuple(k for k in range(36) if int(v)>>k&1)
            hist[cut]+=int(c)
    return hist
def tri(n,d):
    k=min(max(n-1,0),d)
    return n-2+k if k else 0
def tariff(hist):
    N=sum(hist.values());assert N==102400
    base=collections.Counter();costs=collections.Counter()
    for path,c in hist.items():
        tail=tuple(i for i in path if i>18)
        m=max(i for i in path if i<=18)
        j=path.index(m);p=(m,)+tail
        if not tail:continue
        g=m-path[j-1] if m else 0
        base['pack']+=c*(m-g)
        for a,b in zip(p,p[1:]):
            base['high']+=c*(2*a-g);g=b-a
            n=2*(35-b)
            base['each']+=c*(tri(n,a)+tri(n,b))
        base['unpack']+=c*(p[-1]-g)
        for prev in range(18,35):
            start=max(i for i in p if i<=prev)
            for stop in range(prev+1,36):
                sub=[k for k in p if prev<k<=stop]
                if not sub:continue
                k=start;v=0
                for l in sub:
                    n=2*(stop-l)
                    v+=tri(n,k)+tri(n,l)
                    k=l
                if stop<35:
                    n=2*(35-k)
                    v+=tri(n,start)+tri(n,k)
                costs[prev,stop]+=v*c
    ref=read(ROUND/'astra_join'/'receipt.json')['PROJECTED']['per_path_models']['weighted']['products_per_direction_sum']
    if len(hist)>1:
        for name in ('pack','high','unpack'):assert base[name]==ref[name]
        assert base['each']==ref['unit_A']+ref['unit_D']
    fixed=base['high']+base['pack']+base['unpack']
    variants=[]
    for bound in range(1,18):
        dp={18:(0,())}
        for t in range(19,36):
            dp[t]=min((dp[i][0]+costs[i,t],dp[i][1]+(t,)) for i in range(max(t-bound,18),t))
        v,plan=dp[35]
        price=84*(fixed+v)/N
        variants.append(dict(bound=bound,cuts=plan,profile_averaged_T=price,
            whole_B=score(889,price+94896+COST+S3),margin_300_T=entry_budget()['replace_tail_and_right_exclusive_T']+11340-price,
            margin_290_T=entry_budget(goal=290)['replace_tail_and_right_exclusive_T']+11340-price))
    return dict(number_of_paths=len(hist),priced_rows=N,common_count=dict(base),schedules=variants)
def advance(z,levels,limit):
    # Compute the last admissible rows from a short prefix. Controls used here
    # are from that prefix. An unknown jump beyond limit is left untouched.
    prev=z.copy();start=levels.copy()
    for m in range(0,limit):
        ids=np.flatnonzero(levels==m)
        if not len(ids):continue
        d,q,e=unpack(z[:2*limit,ids],m)
        n=limit-m
        for k,sub in groups(first(e[:n])):
            if k>=n:continue
            h=k+1
            a,b,t=push(d[:,sub],q[:,sub],e[:,sub],h)
            prefix=np.vstack([np.stack([a[1:],b],axis=1).reshape(2*(m+h),-1),t])
            z[:2*limit,ids[sub]]=prefix
            levels[ids[sub]]=m+h
    if limit==35:return
    # Use the old E exactly once in the long update. This code retains
    # prev for the product: not a free, in-place simultaneous readout.
    for pair,sub in groups(36*start+levels):
        m,j=divmod(pair,36)
        if m==j:continue
        d,_,e=unpack(prev[:,sub],m);a,b,v=unpack(z[:,sub],j)
        L=70-2*j
        top=prod(a,e)[2*(j-m):2*(j-m)+L]
        w=series(top,d,L)
        eq(w[:2*(limit-j)],v[:2*(limit-j)])
        z[2*j:,sub]=w
def retreat(z,levels,limit):
    # No saved old rows, quotient tape or branch list. Compose the reversed
    # steps only on the short numerator. Restore the high tail once.
    pending=collections.defaultdict(list)
    for k,i in groups(levels):
        if k<=limit:continue
        ids=np.arange(len(levels))[i]
        a,b,v=unpack(z[:,i],k)
        pending[k].append((ids,a,b,a[:0],np.ones_like(a[:1]),k))
    for k in range(35,-1,-1):
        for ids,a,b,u,v,end in pending[k]:
            if k<=limit:
                last,_,y=unpack(z[:,ids],end)
                w=blank(70-2*k,len(ids));w[:len(u)]=u
                if len(y):w[2*(end-k):]=prod(a,y)[:len(y)]
                z[:,ids]=join(a,b,series(w,last,len(w)))
                levels[ids]=k
                continue
            for n,sel in groups(first(b)):
                h=n+1;assert h<=k
                rho=I[b[n,sel]]
                d=mul(b[n:,sel],rho);alpha=series(a[:,sel][:h+1],d,h+1)
                rem=a[:,sel]^prod(d,alpha);assert not rem[:h+1].any()
                q=mul(rem[h+1:],I[rho])
                y=prod(alpha,v[:,sel])
                if len(u):y[h+1:]^=mul(u[:,sel],b[n,sel])
                x=np.vstack((blank(h-1,len(rho)),mul(v[:,sel],rho)))
                pending[k-h].append((ids[sel],d,q,x,y,end))
def test(src,plan):
    ht=hashlib.sha256();hf=hashlib.sha256()
    for pos,s in pieces(src):
        z=blank(70,s.shape[1]);m=np.full(s.shape[1],-1,np.int32)
        for i,n,d,p1,q,e in packets(s):
            m[i]=len(q);z[:,i]=join(d,q,e)
        before=z.copy();original=m.copy()
        for level in plan:advance(z,m,level)
        eq(degree_code(z),m)
        ht.update(z.T.astype('<u2').tobytes());hf.update(before.T.astype('<u2').tobytes())
        # Only the last pair positions of z determine the terminal degree.
        k=degree_code(z)
        for level in reversed((18,)+tuple(plan[:-1])):retreat(z,k,level)
        eq(z,before);eq(k,original)
        if pos==0:print('VERIFIED fixed groups',len(src),plan,flush=True)
    return dict(rows=len(src),terminal_hash=ht.hexdigest(),frame_hash=hf.hexdigest(),state_errors=0,reverse_errors=0)
def access(src):
    # A and B at m+t, remaining E from the old scan, plus the old low E
    # and precisely the D coefficients read by a final division.
    s=src[96000:100096].T.astype(np.int32)
    rows=[]
    for ids,n,d,p1,q,e in packets(s):
        if len(q)!=18 or len(ids)<3000:continue
        for t in (1,2,3,4,5,6,8):
            z=join(d,q,e);idx=np.full(len(ids),18,np.int32)
            advance(z,idx,18+t)
            sample=np.flatnonzero(idx==18+t)[:2048]
            assert len(sample)==2048
            A,B,_=unpack(z[:,sample],18+t);b=34-2*t
            data=np.vstack((A[1:],B,e[2*t:,sample],e[:2*t,sample],d[1:1+min(18,b-1),sample])).T.astype('<u2')
            rank=affine(data);assert rank==12*data.shape[1]
            rows.append(dict(jump=t,rows=len(sample),sha=sha(data),rank=rank))
    assert len(rows)==7
    return rows
def main():
    src=source()
    table=tariff(paths(src[:102400]))
    normal=tariff({tuple(range(36)):102400})
    static=min(normal['schedules'],key=lambda x:x['profile_averaged_T'])
    best=min(table['schedules'],key=lambda x:x['profile_averaged_T'])
    print('PROJECTED full normal',static,flush=True)
    if '--access' in sys.argv:
        print('VERIFIED ranks',[(r['jump'],r['rank']) for r in access(src)],flush=True)
        return
    print('PROJECTED',table['schedules'][0],best,flush=True)
    plan=best['cuts']
    designed=test(extras(),plan);local=test(small(src),plan)
    if '--fast' in sys.argv:return
    g=read(ROUND/'receipts'/'sweep.json')['VERIFIED']
    for tag,a in [('local',local),('designed',designed)]:
        assert a['terminal_hash']==g[tag]['final_DQ_sha'] and a['frame_hash']==g[tag]['frame_sha']
    ranks=access(src)
    print('VERIFIED ranks',[(r['jump'],r['rank']) for r in ranks])
    write('blocks',dict(scope='Word-level fixed groups. Input and output widths 70 words. Extra old operands for the long product are explicitly retained for this test.',
        weighted=102400,historical=14,source_hash=sha(src),local=local,designed=designed,rank_witnesses=ranks,
        schedule=plan),
        dict(model='Optimistic averaged separate bilinear charges. Gives the simultaneous old frame and new denominator, head and carry, controls and full normalization for free. Width 889 is a counterfactual if these operands are held.',
          table=table,best=best,full_normal_optimum=static,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
