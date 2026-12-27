"""Independent nearest-subset check with explicit eighth-turn correction. CF and ideal folding checks."""
from r2_make import *
def lattice(R):
    f=R-10;unit=1<<61;scale=243;W=int(round(unit/float(scale)));step=W>>f
    # last trit shifted. Enumerate coarse offsets as signed values to make the lift explicit.
    coarse=[0]
    for j in range(1,6):
        w=int(round(unit/(3.**j)));u=int(round(step/(2.**j)))
        for ang in [w if j==5 else -w,w+u]:
            coarse+=[a+ang for a in coarse]
    bins=[[] for _ in range(243)]
    for v in coarse:
        b=((v*243+unit//2)//unit)%243
        bins[b].append(v)
    tr=load('truth');C=Counter()
    for x in chunks():
        I=idx(x);goal=tr[I,0];tar=goal&(unit-1)
        ix=(tar//W).clip(0,242)
        res=np.empty(len(x),np.int64)
        for q in np.unique(ix):
            i=(ix==q);y=tar[i]
            best=np.full(len(y),unit,dtype=np.int64)
            for c in bins[int(q)]:
                a=(c%unit)
                if a>int(q)*W+unit//2:a-=unit
                k=np.clip((y-a+step//2)//step,0,(1<<f)-1)
                diff=y-(a+step*k)
                win=abs(diff)<abs(best);best[win]=diff[win]
            # Neighboring grids can win only at the two endpoints.
            for j in (int(q)-1,int(q)+1):
                for v in bins[j%243]:
                    a=v%unit
                    a+=((j*W-a+unit//2)//unit)*unit
                    if j<int(q):a+=step*((1<<f)-1)
                    diff=y-a
                    win=abs(diff)<abs(best);best[win]=diff[win]
            res[i]=best
        # The selected coarse angles may be translated by eighths, and J carries that translation.
        full=(tar-res)+((goal-tar)>>61)*unit
        assert np.all((goal-full)==res)
        sl=tr[I,1]-abs(res)
        C['bad']+=int((sl<0).sum());C['n']+=len(sl)
        if sl.min()<C.get('margin',2**64):C['margin']=int(sl.min());C['margin_x']=int(x[sl.argmin()])
    C['price']=price(R,C['margin'],1)
    return dict(C)
def cf():
    out={}
    for m in range(3,13):
        best=np.zeros(5)
        for x in chunks():
            k=main_k(x,None);n=x<<(2*k)
            q=np.sqrt(n.astype(float))*(2.**(m-10))
            a=(2*np.floor(q)+1)*(2.**(9-m))
            t=0
            for i in range(5):
                best[i]=max(best[i],float(np.max(np.abs(np.sqrt(n)/(a+t)-1))*(1<<24)))
                t=(n-a*a)/(2*a+t)
        out[m]=dict(depth=int(np.nonzero(best<1)[0][0])+1,ratios=best.tolist())
    return out
if __name__=='__main__':
    out={}
    for R in [29,28]:
        out[R]=lattice(R);print(R,out[R],peak(),flush=True)
    out['cf']=cf()
    print(out['cf'],peak())
    save('independent',out)