"""Exact integer slope and intercept ranges for one-direct-add interpretations of exp17."""
from r2_make import *
def signedbits(mx,mn):
    return max(int(mx).bit_length(),int(-mn-1).bit_length())+1
def segment(m):
    sb,db={6:(5,5),5:(6,5),4:(8,7)}[m]
    w=25-m;t=w+1-sb
    s=np.arange(-(1<<(sb-1)),1<<(sb-1))
    u=((s<<t)+(1<<(t-1)))*2.**-25
    d=(np.arange(1<<db)+.5-(1<<(db-1)))*2.**(t-db-25)
    y=(1<<27)*((1-u)**(-.5)-1-.5*u-.375*u*u)
    slope=(1<<27)*(.5*(1-u)**(-1.5)-.5-.75*u)
    Y=np.rint(y[:,None]+slope[:,None]*d[None,:]).astype(np.int64)
    def line(row,f):
        L=1<<f;n=len(row)-1
        db=int((row[-1]-row[0])*L)
        B=np.arange((db-L)//n,(db+L)//n+1)
        if len(B)>8192:return None
        a=np.array(row)[:,None]*L-np.arange(n+1)[:,None]*B[None,:]
        lo=a.max(axis=0);hi=a.min(axis=0)+L-1
        ok=np.flatnonzero(lo<=hi)
        if not len(ok):return None
        b=int(ok[0]);A=int(lo[b]);T=int(B[b])
        assert all((A+i*T)>>f==int(v) for i,v in enumerate(row))
        return A,T
    for f in range(19):
        found=[line(row,f) for row in Y]
        if all(r is not None for r in found):break
    assert all(r is not None for r in found)
    A,B=np.array(found,dtype=np.int64).T
    diff=Y+Y[::-1,::-1]
    return dict(m=m,nsegments=len(Y),dubit=db,interval=[int(Y.min()),int(Y.max())],
        unique_rows=len(np.unique(Y,axis=0)),opposite_sum=[int(diff.min()),int(diff.max())],f=f,
        A_signed=signedbits(A.max(),A.min()),B_unsigned=int(B.max()).bit_length(),
        exact_rows=int(np.sum(Y==((A[:,None]+B[:,None]*np.arange(len(d)))>>f))))
def audit(m):
    inp=load('d'+str(m));mi=int(inp['p'].min());ma=int(inp['p'].max())
    used=np.zeros(ma-mi+1,np.bool_)
    for j in range(0,N,65536):used[inp['p'][j:j+65536]-mi]=True
    st=Counter()
    for b in range(mi,ma,32768):
        v=np.arange(b,min(b+32769,ma+1),dtype=np.int64)
        C,err=ddho(v,m)
        diff=np.diff(2*v+C)
        st['nonincrease']+=int(np.sum(diff<=0))
        st['one']+=int(np.sum(diff==1))
        st['unparked_outside']+=int(np.sum(sg(2*v[:-1]+C[:-1],27-m)!=2*v[:-1]+C[:-1]))
        mask=used[v[:-1]-mi]&used[v[1:]-mi]
        st['consecutive_pairs']+=int(mask.sum())
        st['reachable_equal']+=int(np.sum(mask&(diff==0)))
        ranges(st,delta=diff,err=err)
    st['reachable_distinct']=int(used.sum())
    st['actual_outside']=int(np.sum(sg(inp['u'],27-m)!=inp['u']))
    st['segment']=segment(m)
    print(m,dict(st),peak(),flush=True)
    return dict(st)
if __name__=='__main__':save('ho',{m:audit(m) for m in (4,5,6)})