"""Paired signed-digit identities and conditional trace lower bounds."""
from confirm import *
def paired(p,T,D,check=True):
    u,rows,g,B=make_terms(p,T,D)
    k=(p>>7)&15
    pairs=[];chosen=[]
    for j in (0,2):
        v=(16<<j)-1-2*(B>>(4-j))
        hi=(k>>(j+1))&1
        factor=3-2*(hi^((k>>j)&1))
        z=factor*v+1-2*((B>>(3-j))&1)
        out=(1-2*hi)*z
        if check:assert np.array_equal(out,rows[j]+rows[j+1])
        pairs.append(out);chosen.append(z)
    total=16*(p%128)+g+sum(pairs)
    assert np.array_equal(u,(p>>7)*256+2*(total>>4)+(k&1))
    return u,pairs,chosen,g,B
def rank_pairs(T,D):
    x=np.arange(1,65537,dtype=np.int64)
    k,n,q,d,g=inputx(x)
    p=second(~tapered(g,d,5,12,5)[0],d)^np.maximum(0,k-7)
    u,rows,z,g,B=paired(p,T,D)
    base=[(p,19),(q,7),(np.minimum(k,7),3),(np.ones_like(p),1)]
    end=[(u,20)]+base[1:]
    rb,re=rank(base),rank(end)
    out={}
    for mode in ('sums_only','sums_and_B','sums_and_B_and_T','sums_and_B_and_T_and_selected','sums_and_B_and_T_and_rows'):
        rr=[]
        for order in permutations(range(2)):
            total=g+16*(p%128)
            cols=[(total>>1,10)]
            if mode!='sums_only':cols.append((B,8))
            if '_T' in mode:cols.append((T[(p>>11)+128],15))
            for j in order:
                total+=rows[j]
                if mode.endswith('selected'):cols.append((z[j]>>1,6+2*j))
                if mode.endswith('rows'):cols.append((rows[j]>>1,6+2*j))
                cols.append((total>>1,10))
            R=rank(base+end+cols)
            rr.append(dict(order=list(order),rank=R,clean_return_lower=2*R-rb-re,any_return_lower=2*R-rb-37))
        out[mode]=min(rr,key=lambda d:d['rank'])
    return dict(sample=65536,base=rb,end=re,trace=out)
if __name__=='__main__':
    data=json.loads((HERE/'candidate.json').read_text())
    T,D=(np.array(data[v]) for v in ['T','D'])
    p=np.arange(-262144,262144,dtype=np.int64)
    u,r,z,g,B=paired(p,T,D)
    bounds=rank_pairs(T,D)
    report=dict(P_codes=len(p),pair_disagreements=0,raw_ranges=[[int(a.min()),int(a.max())] for a in r],
        inverse_collision_count=len(p)-len(np.unique(u)),restricted_ranks=bounds)
    print(report)
    (HERE/'pairs.json').write_text(json.dumps(report,indent=2)+'\n')
