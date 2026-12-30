"""Couple the rounding of different cells to the order of the reversible writes.
For a block of at most 32 cells the wrap can only touch its two end cells,
because |3*dW| <= 93 < 128. Their parities decide injectivity.
"""
from trits import intervals
from outside import *
def choose(depths, slack=1, relaxed=0):
    t,h,m=intervals()
    counts=np.load(A/'next/atlas.npz')['count']
    if relaxed:
        at=np.load(A/'next/atlas.npz')
        m=np.where((at['invalid']==0)&(h%3==0)&(h>=0),at['margin'],-10**15)
    leaves=[]
    for i in range(len(t)):
        old=int(W[i])
        if counts[i]==0:
            leaves.append({(j,j):(int(old!=j),[j]) for j in range(max(old-1,0),old+2)})
            continue
        row={}
        for u,w in zip(h[i],m[i]):
            if w<(slack if not relaxed else -relaxed):continue
            val=int(u)//3
            row[val,val]=(int(val!=old)+(val-old)**2+100000*int(w<slack)+max(0,-int(w))//10000,[val])
        assert row
        leaves.append(row)
    weights={b:(1<<35) for b in depths} if type(depths)!=dict else depths
    for b in range(8,21):
        out=[]
        for z in range(0,len(leaves),2):
            best={}
            for (f,l),(lc,L) in leaves[z].items():
                for (g,r),(rc,R) in leaves[z+1].items():
                    if abs(l-g)>1 or (b==20 and l!=g):continue
                    penalty=weights.get(b,0) if r>f and (r-f)%2==0 else 0
                    cost=lc+rc+penalty
                    k=(f,r)
                    if k not in best or cost<best[k][0]:best[k]=(cost,L+R)
            assert best
            out.append(best)
        leaves=out
    loss,z=min(cost for (f,r),cost in leaves[0].items() if abs(f-r)<=1)
    z=np.array(z,np.int64)
    assert np.max(abs(z-np.roll(z,1)))<=1
    miss={}
    for b in range(8,13):
        a=z.reshape(-1,1<<(b-7))
        diff=a[:,-1]-a[:,0]
        bad=(diff>0)&(diff%2==0)
        miss[b]=np.flatnonzero(bad).tolist()
    report=dict(missing=miss,changed=int((W!=z).sum()),loss=int(loss))
    if relaxed:
        ii=np.flatnonzero(counts)
        sl=m[ii,20+3*z[ii]-h[ii,20]]
        report.update(bad=ii[sl<slack].tolist(),slack=int(sl.min()))
    return z,report

def collision(z,b,p):
    u=2*p+3*z[(p>>6)+4096]
    mask=(1<<b)-1
    mid=((p*2)&~mask)|(u&mask)
    return int(len(mid)-len(np.unique(mid)))

if __name__=='__main__':
    for depths in [[12],[10],[9,10],[9,10,11,12]]:
        for relaxed in (0,50000000):
            z,a=choose(depths,relaxed=relaxed)
            print(depths,relaxed,a['changed'],[len(a['missing'][i])for i in range(8,13)],a.get('slack'),a.get('bad',[])[:20],flush=True)

