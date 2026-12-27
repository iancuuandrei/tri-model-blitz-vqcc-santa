"""Round 2 signed multiplicative prefix, coupled decoder experiments on all inputs."""
from common import *
from bkm import schedule
def trace(xs,stop=14):
    k,n=scale(xs)
    t=n*36
    y=np.full_like(xs,3<<39)
    h=np.zeros_like(n)
    js,cuts=schedule(26,27,(7,22))
    for j,c in zip(js[:stop],cuts[:stop]):
        j=int(j);b=(t<=c).astype(I);s=b*2-1
        h=h*2+b
        y+=(s*y+(1<<(j-1)))>>j
        t+=(2*s*t+(t>>j)+(1<<(j-1)))>>j
    return k,n,y,h,t-(1<<26)
def prefix_word(h):
    p=np.full_like(h,3<<39)
    for i,j in enumerate(schedule(26,27,(7,22))[0][:14]):
        j=int(j)
        s=2*((h>>(13-i))&1)-1
        p+=(s*p+(1<<(j-1)))>>j
    return p
def roundq(P,b):
    return (P+(1<<(39-b)))>>(40-b)
def main():
    variants={str((b,round_to)):{} for b in range(8,14) for round_to in (40,27,26,25)}
    rows=np.zeros((11,1<<14),I);freq=np.zeros_like(rows)
    ext=[1<<60,-(1<<60)]
    for xs in chunks(65536):
        k,n,p,H,u=trace(xs)
        ref=reference(xs)
        rows[k,H]=p
        np.add.at(freq,(k,H),1)
        ext=[min(ext[0],int(u.min())),max(ext[1],int(u.max()))]
        for b in range(8,14):
            z=p-((roundq(p,b)*u)<<(13-b))
            for r in (40,27,26,25):
                q=z if r==40 else roundq(z,r)
                theta=q.astype(U)<<(53-r+k).astype(U)
                check(variants[str((b,r))],xs,theta,ref)
    Y=rows[rows!=0]
    all_h=np.flatnonzero(rows.sum(0))
    k,h=np.nonzero(rows)
    stats=dict(active_H=len(all_h),active_H_k=len(Y),unique_U_extent=ext,
        prefix_by_k=(rows!=0).sum(axis=1).tolist(),max_x_per_Hk=int(freq.max()),
        raw_Y_range=[int(Y.min()),int(Y.max())])
    encoding={}
    for b in range(8,14):
        y=prefix_word(all_h)
        g=roundq(y,b)
        cnt=np.unique(g,return_counts=True)[1]
        marks=(int(cnt.max())-1).bit_length()
        data=dict(unique=len(cnt),maximum=int(cnt.max()),tag=marks,
            min=int(g.min()),max=int(g.max()),distribution=np.bincount(cnt).tolist())
        byshift=[]
        for cap in range(11):
            idx=k<=cap
            coded=roundq(Y[idx],b)<<k[idx]
            n=np.unique(coded,return_counts=True)[1]
            byshift.append([cap,len(n),int(n.max()),(int(n.max())-1).bit_length(),int(coded.max()).bit_length()])
        data['with_scale']=byshift
        encoding[b]=data
    print(stats)
    for b,d in encoding.items():print(b,d['unique'],d['maximum'],d['tag'],d['min'],d['max'],d['with_scale'][-1])
    for key,v in variants.items():print(key,v['fails'],v['margin_units'],round(v['max_ratio'],4))
    save('r2_gain',dict(variants=variants,stats=stats,encoding=encoding),['common.py','bkm.py','r2_gain.py'])
if __name__=='__main__':main()
