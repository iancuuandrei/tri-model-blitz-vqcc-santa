"""Confirm the new correction using the original Python phase oracle, in batches."""
from adapt import *
from fold import care
from budget import rank
from itertools import permutations
def make_terms(p,T,D):
    a=2*(p>>11)+1
    w=(p>>7)&15
    idx=(p>>11)+128
    B=((3*a)>>3)+128+D[idx]
    rows=[sum((1-2*(((B>>i)^(w>>j))&1))<<(i+j-4) for i in range(4-j,8)) for j in range(4)]
    g=T[idx]+8*(1-(w&1))
    u=2*p+2*((g+sum(rows))>>4)+(w&1)
    return u,rows,g,B
def rank_test(T,D):
    x=np.arange(1,65537,dtype=np.int64)
    k,n,q,d,g=inputx(x)
    p=second(~tapered(g,d,5,12,5)[0],d)^np.maximum(0,k-7)
    u,rows,g,B=make_terms(p,T,D)
    base=[(p,19),(q,7),(np.minimum(k,7),3),(np.ones_like(p),1)]
    end=[(u,20)]+base[1:]
    rb,re=rank(base),rank(end)
    out={}
    for mode in ('sums_only','sums_and_B','sums_and_B_and_T'):
        rr=[]
        for order in permutations(range(4)):
            total=g+16*(p%128)
            cols=[(total>>1,10)]
            if mode!='sums_only':cols.append((B,8))
            if mode.endswith('_T'):cols.append((T[(p>>11)+128],15))
            for j in order:
                total+=rows[j]
                cols.append((total>>1,10))
            assert np.array_equal(u,(p>>7)*256+2*(total>>4)+((p>>7)&1))
            R=rank(base+end+cols)
            rr.append(dict(order=list(order),rank=R,clean_return_lower=2*R-rb-re,any_return_lower=2*R-rb-37))
        out[mode]=min(rr,key=lambda d:d['rank'])
    return dict(sample=65536,base=rb,end=re,trace=out)
def verify(T,D):
    p=np.arange(-262144,262144,dtype=np.int64)
    u=make_terms(p,T,D)[0]
    unq=len(np.unique(u))
    assert unq==len(p)
    ans=dict(all_codes=unq,collisions=0,all_codes_before_clipping=care(p,u,7))
    del p,u
    delta=np.array(sol['delta'],dtype=np.int64)
    table=(((np.arange(256)[:,None]>>np.arange(8))&1)@np.pad(delta,(0,7)).reshape(5,8).T).T
    worst=2**62; bad=0;worstx=0;invalid=0
    for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        k,n,q,d,g=inputx(x)
        p=second(quotient(g,d,'24444444')[0],d)^np.maximum(0,k-7)
        u=make_terms(p,T,D)[0]
        y,r=main(q,u)
        w=observable(y,k)^(((1^(y>>5)^(y>>6)^(y>>13)^(y>>14))&(k==9))<<11)
        target,tol=reference(x)
        off=np.where(x==1,7,np.where(x==2,4,np.where(x==3,3,0)))
        z=((w.astype(np.uint64)<<28)+(off.astype(np.uint64)<<61)-target).view(np.int64)
        for j in range(5):z+=table[j,(w>>(8*j))&255]
        slack=tol-np.abs(z)
        invalid+=int(np.sum((y<1<<25)|(y>=1<<26)|(u<-(1<<19))|(u>=(1<<19))|((u^p)<0)))
        bad+=int(np.sum(slack<=0))
        if slack.min()<worst: worst=int(slack.min());worstx=int(x[slack.argmin()])
        if not i:ans.update(scale_pre=len(set(zip(q[:255],p[:255]))),scale_post=len(set(zip(q[:255]%8,y[:255],r[:255]%4))))
    assert not bad and not invalid and ans['scale_pre']==ans['scale_post']==255
    import math
    charge=33/4*(.56*math.log2(2**64*33/(math.pi*worst))+5.3)+0.25
    ans.update(samples=N,phase_errors=bad,invalid=invalid,min_slack=worst,worst_x=worstx,phase=charge)
    return ans
if __name__=='__main__':
    shape,T,D,v=try_set(8,7,2,2)
    assert np.array_equal(make_terms(cen,T,D)[0],2*cen+v)
    val=verify(T,D)
    rr=rank_test(T,D)
    B=[dict(Q=Q,pair=pair,other=729.5,phase=val['phase'],strict_limit_including_scale=58000/Q-729.5-pair-val['phase'],strict_limit_if_scale_10=58000/Q-729.5-pair-val['phase']-10) for Q,pair in [(36,514.5),(35,525)]]
    print(val,rr,B,flush=True)
    (HERE/'candidate.json').write_text(json.dumps(dict(shape=shape,numeric=val,conditional_budget=B,restricted_ranks=rr,T=T.tolist(),D=D.tolist(),angle_deltas=sol['delta']),indent=2)+'\n')
