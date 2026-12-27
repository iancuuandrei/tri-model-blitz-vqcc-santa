# SPDX-License-Identifier: Apache-2.0
"""Search a cheaper dyadic polynomial while allowing a small collection of exact exceptions."""
from reduce import *
from search import series
def test(name):
    sp,t,l,h,Y=problem(name,0,1)
    m,cr=sp['s'][:2]
    b=27-m-sp['L']
    _,z,bi,km,_=series(m,cr,sp['L'],0)
    # Binary Walsh characters at singleton, pair, triple and existing masks.
    names=sorted({int(j) for j in sp['terms']}|set(km)|{i for i in range(1,1<<b) if i.bit_count()<=2 or (i.bit_count()<=3 and i%8==0)})
    masks=np.stack([(np.bitwise_count((t&i).astype(np.uint32))&1) for i in names]).astype(np.int32)
    w=np.array([km.get(j,0) for j in names],np.int32)
    cur=w@masks
    def errs(v):return np.maximum(l-v,0)+np.maximum(v-h,0)
    init=min(range(bi-10,bi+11),key=lambda j:(np.sum(errs(cur+j)**2),np.sum(errs(cur+j))))
    cur+=init
    def cost(w):return len(packed(dict(zip(names,map(int,w))),init,b,sp['L']+1))
    print(name,len(names),'before',np.sum(errs(cur)>0),np.max(errs(cur)),cost(w),flush=True)
    for it in range(50):
        base=(errs(cur)**2).sum()
        if not base:break
        ix=np.flatnonzero((cur<=l)|(cur>=h))
        M=masks[:,ix]
        choices=[]
        for d in (-1,1):
            delta=errs(cur+d)**2-errs(cur)**2
            nw=M@delta[ix].astype(np.int32)
            for s,key in [(1,nw),(-1,nw.sum()*0+int(delta.sum())-nw)]:
                j=int(np.argmin(key))
                choices.append((key[j],s,d,j))
        score,s,d,j=min(choices)
        if score>=0:break
        w[j]+=s*d
        if s<0:init+=d;cur+=d
        cur+=s*d*masks[j]
        print('select',it,names[j],np.sum(errs(cur)>0),np.max(errs(cur)),cost(w),flush=True)
    sp.update(g=0,bias=int(init),terms={k:int(v) for k,v in zip(names,w) if v},exceptions=np.flatnonzero(errs(cur)>0).tolist())
    Path(f'analysis/approx{name}.json').write_text(json.dumps(sp,indent=2))
if __name__=='__main__':
    for job in sys.argv[1:]:test(job)
