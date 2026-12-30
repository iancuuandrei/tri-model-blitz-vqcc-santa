# SPDX-License-Identifier: Apache-2.0
"""Shared sparse supports, independent edge supports, and pruned bank tries."""
from narrow127 import *
from math import ceil
ONE=1<<128
def dress(e,mask,reverse=False):
    pivot=next(each(mask&(ONE-1)))
    e.add((mask&(ONE-1))^(1<<pivot),pivot)
    if mask&ONE:e.x(pivot)
    return pivot
def trie(e,p,h,active):
    # A branch with no legal sibling needs no AND. Use parent XOR child to recover the other sibling.
    leaf={};clean=[]
    def visit(start,bit,form):
        if not any(start<=v<start+(1<<(bit+1)) for v in active):return
        if bit<0:leaf[start]=form;return
        mid=start+(1<<bit)
        if mid>=h:visit(start,bit-1,form);return
        if form==ONE:right=1<<(p+bit)
        else:
            q=dress(e,form);d=e.feature(q,p+bit,'trie');dress(e,form)
            clean.append((d,form,p+bit));right=1<<d
        visit(start,bit-1,form^right);visit(mid,bit-1,right)
    visit(0,10-p,ONE)
    return leaf,clean
def drop(e,clean):
    for d,form,bit in reversed(clean):
        u=dress(e,form);e.release(d,u,bit);dress(e,form)
def add_form(e,mask,target):
    if mask&ONE:e.x(target)
    e.add(mask&(ONE-1),target)
def fold(e,leaf,clean):
    # A row dependence of the decoder on active leaves can vacate an earlier
    # wire. Use only later targets so its original AND controls stay intact.
    basis={}
    for d,form,bit in reversed(clean):
        x=sum(((mask>>d)&1)<<i for i,mask in leaf.items())
        change=0
        while x:
            if x.bit_length() not in basis:break
            v,m=basis[x.bit_length()];x^=v;change^=m
        if x:basis[x.bit_length()]=(x,change^(1<<d));continue
        for i in each(change):e.cx(d,i)
        for i in leaf:leaf[i]&=~(1<<d)
        q=dress(e,form);e.release(d,q,bit);dress(e,form)
        return d,form,bit,change
    raise IndexError('no dependent high coordinate')
def pruned(w,active,p):
    e=Emit(w.shape[1])
    m=1<<p;H=ceil(len(w)/m)
    idx=set((np.flatnonzero(w.any(1))//m).tolist())
    leaf,clean=trie(e,p,H,idx)
    saved=fold(e,leaf,clean) if len(e.free)==m-p-2 else None
    cnt=[];low=lowbasis(e,p,0,m,'low',cnt)
    # Restrict the high span to the active bank indicators. Outside support every high form is zero.
    poly=mobius(np.pad(w,((0,m*H-len(w)),(0,0))).reshape(H,m,-1).transpose(1,0,2))
    for j,b in active:
        hs=[]
        for i in range(m):
            v=0
            for k in each(pack(poly[i,:,j]>>b&1)):v^=leaf[k]
            hs.append(v)
        dest=11+7*j+b
        spill=poly[0,:,j]>>b&1
        for i in range(1,m-1,2):
            u,v=low[i],low[i+1]
            add_form(e,hs[i+1],u);add_form(e,hs[i],v)
            e.ccx(u,v,dest,'writes')
            add_form(e,hs[i],v);add_form(e,hs[i+1],u)
            e.cx(low[i|(i+1)],dest)
            spill^=(poly[i,:,j]&poly[i+1,:,j])>>b&1
        if hs[-1]==ONE:e.cx(low[m-1],dest)
        elif hs[-1]:
            q=dress(e,hs[-1]);e.ccx(q,low[m-1],dest,'writes');dress(e,hs[-1])
        rem=0
        for k in each(pack(spill)):rem^=leaf[k]
        add_form(e,rem,dest)
    cleanall(e,cnt)
    if saved is not None:
        d,form,bit,change=saved
        q=dress(e,form);assert e.feature(q,bit,'reload')==d;dress(e,form)
        for i in each(change):e.cx(d,i)
    drop(e,clean)
    return e
def indicator(i,num,base):
    # Punctured ANF expansion of the minterm.
    return (ONE if i==0 else 0)|sum(1<<base[k] for k in range(1,num) if k&i==i)
def dnf(w):
    e=Emit(w.shape[1]);clean=[]
    low=lowbasis(e,5,0,32,'low',clean);high=lowbasis(e,6,5,50,'high',clean)
    for a in np.flatnonzero(w.any(1)):
        lo=indicator(int(a)%32,32,low);hi=indicator(int(a)//32,50,high)
        u=dress(e,lo);v=dress(e,hi)
        t=e.feature(u,v,'rows')
        e.fan(t,sum(int(x)<<(7*j) for j,x in enumerate(w[a])))
        e.release(t,u,v);dress(e,hi);dress(e,lo)
    cleanall(e,clean)
    return e
def build(kind,k):
    a=1588
    rng=np.random.default_rng(127035)
    w=np.zeros((a,5),'u1')
    active=[(i,b) for i in range(1 if kind=='edge' else 5) for b in range(6)]
    perm=rng.permutation(a)
    for j in sorted({i for i,b in active}):
        rows=np.arange(a) if kind=='prefix' else rng.permutation(a) if kind=='independent' else perm
        w[rows[:k],j]=rng.integers(1,64,size=a,dtype='u1')[:k]
    return w,active
def pursuit(kind,k):
    w,active=build(kind,k)
    support=int(w.any(1).sum())
    options=[]
    if kind=='prefix':
        for p in range(1,6):
            if (1<<p)-p-1+ceil(k/(1<<p))-1>82:continue
            try:e=pruned(w,active,p)
            except IndexError:continue
            options.append((f'trie-{p}',e))
    if kind=='edge':
        p,e=choose(w,active)
        options.append((f'paired-{p}',e))
    if not options or support+69<min(sum(x.count.values()) for _,x in options):
        if support+69<549:options.append(('minterms',dnf(w)))
        else:options.append(('paired-5',circuit(w,active,5)))
    alg,e=min(options,key=lambda pair:sum(pair[1].count.values()))
    return e,w,dict(support=support,edge_active=k,kind=kind,method=alg,zero_fraction=1-k/1588,high16=len(set((np.flatnonzero(w.any(1))//16).tolist())),rank16=mixed_rank(w,16))
def run(kind,k,tag):
    e,w,d=pursuit(kind,k)
    return verify(f's_{kind}_{tag}',e,w,d,shots=8)
if __name__=='__main__':
    for s in [900,850,800,750,500]:
        for kind in ['prefix','scattered','edge','independent']:
            run(kind,round(1588*(1000-s)/1000),s)
    # Find the adjacent integer supports at each boundary of the prefix schedule and the row-minterm schedule.
    for kind in ['prefix','scattered','independent']:
        todo=set()
        for bound in ([155] if kind=='independent' else [120,155,160]):
            l=1;h=500
            while h-l>1:
                k=(l+h)//2
                if sum(pursuit(kind,k)[0].count.values())<bound:l=k
                else:h=k
            todo|={l,h}
        for k in sorted(todo):run(kind,k,f'k{k}')
