"""Local binary pair and carry-save audit for the new, uniform grids."""
from root3 import *
import psutil
def check(name):
    kw=json.loads(Path(name+'.json').read_text())['kw'];m=kw['m']
    n=m+3;mask=(1<<(n+1))-1;low=(1<<n)-1
    t=8
    seen=np.zeros((1<<(2*m+5)),dtype=bool)
    more={j:np.zeros_like(seen) for j in (1,2,3,4,5,6,7,9,10,11)} if m==7 else {}
    hit=[np.zeros(1<<(2*r+1),dtype=np.uint8) for r in range(1,8)]
    for x in chunks():
        _,d,_,_,U,_=run(x,**kw)
        r=((3<<25)+U)%(d<<(t+2))-(d<<(t+1))
        s=(r<0).astype(np.int64)
        a=(r>>(t-1))&mask
        seen[(((d>>1)-(1<<m))<<(n+2))+(s<<(n+1))+a]=True
        for q,S in more.items():
            r1=((3<<25)+U)%(d<<(q+2))-(d<<(q+1))
            S[(((d>>1)-(1<<m))<<(n+2))+((r1<0).astype(np.int64)<<(n+1))+((r1>>(q-1))&mask)]=True
        mid=(a+(2*s-1)*2*d)&mask
        # exact two-limb CSA representation, ordinary sign still needed
        A=a^(2*d);C=(((a^(s-1))&(2*d))<<1)&mask
        assert np.all(((A+(2*s-1)*C)&mask)==mid)
        for j,h in enumerate(hit,1):
            b=n+1-j
            idx=(s<<(2*j))|((A>>b)<<j)|(C>>b)
            np.bitwise_or.at(h,idx,(1<<(mid>>n)).astype(np.uint8))
    u=np.arange(0,1<<(2*m+4),2,dtype=np.int64)
    s=(u>>n)&1;v=u>>(n+1);d=(1<<(m+1))+2*v+1
    a=(u&low)|(s<<n)
    mid=(a+(2*s-1)*2*d)&mask
    b_f=(mid&(1<<n))|((mid+(2*(mid>>n)-1)*d)&low)
    b_r=(((u>>(n-1))&1)<<n)|(((u&((1<<(n-1))-1))-(1<<(n-2)))&low)
    h2=(b_r&(1<<n))|((b_r-(2*(b_r>>n)-1)*d)&low)
    a_r=(h2-(2*s-1)*2*d)&mask
    key=(v<<(n+2))|(s<<(n+1))
    out=dict(n=N,total=int(seen.sum()),cube_dim=2*m+3,forward_holes=int((~seen[key|a]).sum()),
             forward_xor=int(np.bitwise_xor.reduce(b_f)),reverse_holes=int((~seen[key|a_r]).sum()),
             reverse_xor=int(np.bitwise_xor.reduce(a_r)),csa_top_conflicts=[int((z==3).sum()) for z in hit],
             peak_ws=psutil.Process().memory_info().peak_wset)
    out['other_holes']={j:[int((~S[key|a]).sum()),int((~S[key|a_r]).sum())] for j,S in more.items()}
    if m==7:
        for offset in range(1,1024):
            br=b_r^offset
            mw=(br&(1<<n))|((br-(2*(br>>n)-1)*d)&low)
            ar=(mw-(2*s-1)*2*d)&mask
            if np.all(more[7][key|ar]) and np.bitwise_xor.reduce(ar):
                out['reverse_t7_alternate']=[offset,int(np.bitwise_xor.reduce(ar))];break
            if offset>=16:break
    print(name,out,flush=True)
    return out
if __name__=='__main__':
    d={k:check(k) for k in ('f13','narrow7')}
    Path('pair.json').write_text(json.dumps(d,indent=2)+'\n')