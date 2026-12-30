"""Compress the scale as an odd displacement of U for k>=4. Test injectivity explicitly."""
from confirm import *
dd=json.loads((HERE/'candidate.json').read_text())
T,D=(np.array(dd[i]) for i in ('T','D'))
delta=np.array(json.loads((HERE/'refit.json').read_text())['phase']['delta'])
table=(((np.arange(256)[:,None]>>np.arange(8))&1)@np.pad(delta,(0,7)).reshape(5,8).T).T
def words(x):
    k,n,q,d,g=inputx(x)
    p=second(~tapered(g,d,5,12,5)[0],d)^np.maximum(0,k-7)
    u=make_terms(p,T,D)[0]
    return k,q,p,u
def testx(x,k,q,p,u):
    y,r=main(q,u)
    w=observable(y,k)^(((1^(y>>5)^(y>>6)^(y>>13)^(y>>14))&(k==9))<<11)
    target,tol=reference(x)
    off=np.where(x==1,7,np.where(x==2,4,np.where(x==3,3,0)))
    z=((w.astype(np.uint64)<<28)+(off.astype(np.uint64)<<61)-target).view(np.int64)
    for j in range(5):z+=table[j,(w>>(8*j))&255]
    bad=(y<1<<25)|(y>=1<<26)|(u<-(1<<19))|(u>=(1<<19))|((u^p)<0)
    return np.where(bad,-(1<<58),tol-abs(z))
def keys(k,q,u):
    y,r=main(q,u);f=np.minimum(k,7)&3
    return ((f*128+(q&127))<<20)+(u&1048575),(((f*8+(q&7))<<25)+(y&33554431))*4+(r&3)
def solve(cols,ys):
    n=len(ys);a=list(cols);L=len(a)//2
    mask=lambda x:int.from_bytes(np.packbits(x,bitorder='little'),'little')
    def half(cols):
        choices={0:0}
        for j,c in enumerate(cols):
            bit=mask(c)
            for v,w in list(choices.items()):
                if (v^bit) not in choices or choices[v^bit].bit_count()>w.bit_count()+1:choices[v^bit]=w+(1<<j)
        return choices
    left,right=half(a[:L]),half(a[L:]);want=mask(ys)
    good=[value+(right[key^want]<<L) for key,value in left.items() if key^want in right]
    if good:return min(good,key=lambda v:(v.bit_count(),v))
def run():
    x=np.arange(1,16384,dtype=np.int64)
    k,q,p,u=words(x);assert k.min()==4
    m=np.stack([testx(x,k,q,p,u-1),testx(x,k,q,p,u+1)])
    k0,k1=[keys(k,q,u+v) for v in [-1,1]]
    seen=np.zeros((2,2,len(x)),bool)
    # Count direct conflicts against low scales and the terminal key with 2 scale bits.
    low1=np.empty(N-len(x),np.int64);low2=np.empty_like(low1)
    for j in range(16384,N+1,65536):
        xx=np.arange(j,min(j+65536,N+1),dtype=np.int64)
        l1,l2=keys(*[a for i,a in enumerate(words(xx)) if i!=2])
        low1[j-16384:j-16384+len(xx)]=l1
        low2[j-16384:j-16384+len(xx)]=l2
    gaps=[]
    for i,arr in enumerate([low1,low2]):
        arr.sort()
        gaps.append(int((np.diff(arr)==0).sum()))
        for j in range(2):
            v=(k0,k1)[j][i];seen[j,i]=(arr[np.minimum(len(arr)-1,np.searchsorted(arr,v))]==v)
    print('low duplicates',gaps,'conflicts',seen.sum(axis=2),'both conflict',seen.any(axis=1).all(axis=0).sum(),flush=True)
    mask=seen.any(axis=1)
    assert len(x)==16383
    data=dict(high=len(x),low=N-len(x),low_duplicates=gaps,per_shift_collisions=seen.sum(axis=2).tolist(),phase_errors_by_shift=(m<=0).sum(axis=1).tolist(),xor1_phase_errors=int((testx(x,k,q,p,u^1)<=0).sum()),trials=[])
    for floor in (63973028,1):
        err=(m<floor)|mask
        must=err.any(axis=0)
        result=dict(floor=floor,forced=int(must.sum()),impossible=x[err.all(axis=0)].tolist()[:24])
        f=np.minimum(k,7)&3
        cols={f'{z}{i}':(v>>i)&1 for z,v,b in [('p',p,19),('q',q,7),('f',f,2)] for i in range(b)}
        cols['one']=np.ones_like(x)
        if not result['impossible']:
            value=solve([v[must] for v in cols.values()],err[0,must])
            if value is not None:
                names=[z for i,z in enumerate(cols) if (value>>i)&1]
                plus=sum([cols[z] for z in names],np.zeros_like(x))&1
                shift=2*plus-1
                sl=testx(x,k,q,p,u+shift)
                highkeys=keys(k,q,u+shift)
                dup=[len(x)-len(np.unique(v)) for v in highkeys]
                overlap=mask[plus,np.arange(len(x))]
                assert (sl>=floor).all() and not overlap.any()
                result.update(affine_plus=names,high_min_slack=int(sl.min()),high_worst=int(x[sl.argmin()]),high_duplicates=dup,low_high_conflicts=int(overlap.sum()),positive=int(plus.sum()))
        data['trials'].append(result);print(result,flush=True)
    (HERE/'scale.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':run()
