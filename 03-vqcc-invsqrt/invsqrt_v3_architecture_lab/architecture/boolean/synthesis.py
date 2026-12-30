"""Fit a shared Boolean decision network using per-cell intervals.
Every chosen correction must preserve the phase tolerance over the full
cell and the inverse must be computable from one nearby address.
"""
from foundation import *
from overlap import envelope9
import itertools

def bounds(min_margin=20000000):
    file=BASE/'slack_refined.npy'
    if file.exists():raw=np.load(file,mmap_mode='r')
    else:raw=envelope9(2,mb=5,rb=6,db=4)
    B=raw.reshape(32,32,2,16,45).min(axis=2)
    ok=B>=min_margin
    assert ok.any(axis=3).all()
    lo=ok.argmax(axis=3)-22
    hi=22-ok[:,:,:,::-1].argmax(axis=3)
    assert np.array_equal(ok.sum(axis=3),hi-lo+1)
    lo=np.maximum(lo,-19);hi=np.minimum(hi,7)
    hi[0,:8,:]=np.minimum(hi[0,:8,:],0)
    return lo,hi,B

def propagate(lo,hi,jump):
    # Interval propagation on the line. Independently exact for each row.
    lo,hi=lo.copy(),hi.copy()
    for i in range(1,32):
        lo[:,i]=np.maximum(lo[:,i],lo[:,i-1]-jump)
        hi[:,i]=np.minimum(hi[:,i],hi[:,i-1]+jump)
    for i in range(30,-1,-1):
        lo[:,i]=np.maximum(lo[:,i],lo[:,i+1]-jump)
        hi[:,i]=np.minimum(hi[:,i],hi[:,i+1]+jump)
    assert np.all(lo<=hi)
    return lo,hi

def address_tree(lo,hi,axis_order=(0,1,2)):
    # Share tests among the low three output digits and both high controls.
    @lru_cache(None)
    def split(corner,size):
        section=tuple(slice(k,k+s) for k,s in zip(corner,size))
        l=int(lo[section].max());h=int(hi[section].min())
        if h>=l:return 1,0,(l,h)
        choices=[]
        for axis in axis_order:
            if size[axis]==1:continue
            dims=list(size)
            dims[axis]//=2
            start=list(corner);start[axis]+=dims[axis]
            nl,cl,L=split(corner,tuple(dims))
            nh,ch,H=split(tuple(start),tuple(dims))
            bit=dims[axis].bit_length()-1+[9,4,0][axis]
            choices.append((nl+nh,cl+ch+nl+nh,(bit,L,H)))
        return min(choices,key=lambda p:p[:2])
    count,depth,root=split((0,0,0),lo.shape)
    split.cache_clear()
    return root

def collect(root):
    idx=np.arange(1<<14)
    leaves=[]
    def visit(t,k,path):
        if len(t)==2:
            leaves.append((t,k,path));return
        bit,L,H=t
        sel=(k>>bit)&1
        visit(L,k[sel==0],path+[(bit,0)])
        visit(H,k[sel==1],path+[(bit,1)])
    visit(root,idx,[])
    return leaves

def constrain(root,lo,hi,jump):
    # Merge cells that share a leaf, then propagate neighboring constraints.
    leaves=collect(root)
    group=np.zeros(lo.size,dtype=np.int32)
    for j,(lim,ids,path) in enumerate(leaves):group[ids]=j
    group=group.reshape(lo.shape)
    pair=np.unique(np.stack((group[:,1:],group[:,:-1]),axis=3).reshape(-1,2),axis=0)
    l,h=np.array([p[0] for p in leaves]).T.copy()
    a,b=pair.T
    for _ in range(64):
        old=l.copy(),h.copy()
        for x,y in [(a,b),(b,a)]:
            np.maximum.at(l,x,l[y]-jump);np.minimum.at(h,x,h[y]+jump)
        if np.any(l>h):return None,group,leaves,np.flatnonzero(l>h)
        if np.array_equal(old[0],l) and np.array_equal(old[1],h):break
    else:raise ValueError('propagation')
    v=np.maximum(l,np.minimum(h,0))
    data=v[group]
    assert np.all(np.abs(np.diff(data,axis=1))<=jump)
    return data,group,leaves,None

def solve(jump=3):
    low,high,score=bounds()
    lo,hi=propagate(low,high,jump)
    root=address_tree(lo,hi)
    for loop in range(16):
        data,group,leaves,bad=constrain(root,lo,hi,jump)
        print('iteration',loop,'leaves',len(leaves),'conflicts',0 if bad is None else len(bad),flush=True)
        if bad is None:break
        # Refine only conflicting leaves. Prefer a split across the
        # residual axis when it unlocks the same number of choices.
        it=iter(enumerate(leaves))
        def refine(t):
            if len(t)==3:
                bit,L,H=t
                return (bit,refine(L),refine(H))
            num,(_,ids,path)=next(it)
            if num not in bad or len(ids)==1:return t
            def interval(k):
                return int(lo.ravel()[k].max()),int(hi.ravel()[k].min())
            choices=[]
            for bit in range(14):
                part=(ids>>bit)&1
                if part.min()==part.max():continue
                x,y=interval(ids[part==0]),interval(ids[part==1])
                choices.append((x[1]-x[0]+y[1]-y[0],4<=bit<9,bit,x,y))
            _,_,bit,x,y=max(choices)
            return (bit,x,y)
        root=refine(root)
    else:raise RuntimeError('incompatible leaves')
    assert np.all((low<=data)&(data<=high))
    def reduce_tree(t,iterator):
        if len(t)==2:
            k=next(iterator)[1][0]
            return int(data.ravel()[k])
        bit,L,H=t
        lo=reduce_tree(L,iterator);hi=reduce_tree(H,iterator)
        if lo==hi:return lo
        return [bit,lo,hi]
    packed=reduce_tree(root,iter(leaves))
    report=dict(jump=jump,original_leaves=read(BASE/'onebit.json')['leaves'],
                binary_tree=packed,values=sorted(map(int,np.unique(data))),
                minimum_cell_slack=int(np.take_along_axis(score,data[:,:,:,None]+22,axis=3).min()))
    return data,report

def expand(tree):
    table=np.zeros(1<<14,dtype=np.int64)
    def fill(t,rows):
        if isinstance(t,int):
            table[rows]=t
            return 1
        i,l,h=t
        return fill(l,rows[(rows>>i)&1==0])+fill(h,rows[(rows>>i)&1==1])
    leaves=fill(tree,np.arange(1<<14))
    return table.reshape(32,32,16),leaves

@lru_cache(None)
def rule():
    return expand(read(HOME/'logic.json')['binary_tree'])[0]

if __name__=='__main__':
    data,out=solve()
    actual,n=expand(out['binary_tree'])
    assert np.array_equal(actual,data)
    out.update(leaves=n,cells_changed=int((data!=__import__('packed').rule()).sum()))
    print({k:v for k,v in out.items() if k!='binary_tree'})
    save('logic.json',out)

