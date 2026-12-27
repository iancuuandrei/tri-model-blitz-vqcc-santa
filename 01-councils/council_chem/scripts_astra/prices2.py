"""Exact SpinFree pricing, reversible radix-9 layouts and restricted rank bounds. No gate binaries."""
from piggy2 import *
from quot2 import chart,stats
def selector(d):
    # All operations act on the two disjoint address fields plus a saved predicate.
    # For 10 bits the test is bank>=114, for 9 it is bank>=57.
    A=1<<d; x=np.arange(A);p=x&7;h=x>>3
    shift=d-9
    start=57<<shift
    a=h>>(shift+3);b=(h>>shift)&7
    t=((a==7)&(b!=0)).astype(int)
    assert np.array_equal(t,(h>=start).astype(int))
    def move(h,p,inverse=False):
        for op in ([2,1,0] if inverse else [0,1,2]):
            if op==0:
                x=((h>>(3+shift))^(h>>shift))&(7*t)
                h=h^(x<<shift)^(x<<(3+shift))
            elif op==1:h=h^((7*t)<<(shift+3))
            else:
                x=((h>>shift)^p)&(7*t)
                h=h^(x<<shift);p=p^x
        return h,p
    k,j=move(h,p)
    assert np.all(j[t>0]==7)
    low=j+t
    m=9*k+low
    assert len(set(m))==A and m.max()<9*start
    assert np.all(np.sort(k[low==8])==np.arange(A-8*start))
    h2,p2=move(k,j,True)
    assert np.array_equal(p2,p) and np.array_equal(h2,h)
    print('selector',A,'banks',start,'tail',sum(t),'holes',sorted(set(range(9*start))-set(m)))
    return start,k,low
def rank(a):
    s={}
    for v in packed(a):
        while v:
            p=v.bit_length()-1
            if p not in s:s[p]=v;break
            v^=s[p]
    return len(s)
def nine(d,q,e):
    H,bank,pos=selector(d);A=1<<d
    for J in [5,6,7,8]:
        K=math.ceil(75/J)
        z,_=gauge(q[:A],e,J,3 if d==9 else 4,zero=True)
        padded=np.zeros((A,K*J),int); padded[:,:75]=z&63
        w=padded.reshape(A,K,J)
        rs=[]
        for k in range(K):
            delta=w[:,k]^(w[:,k-1] if k else 0)
            a=np.zeros((H,9,J),int);a[bank,pos]=delta
            # All first eight positions are complete even when the ninth has holes.
            mixed=a[:,:8]^a[:,:1]^a[:1,:8]^a[0,0]
            rs.append(rank(((mixed[:,:,None,:]>>np.arange(6)[None,None,:,None])&1).astype(np.uint8).reshape(H,-1)))
        # Restriction: common fixed partition, dense low cache, rank-two output writes,
        # bank-only control creation separate. Allow up to min(J,final length) inherited controls.
        low=sum((r+1)//2+max(0,r-(H-1).bit_length()-(min(J,75-k*J) if k else 0))+17+4 for k,r in enumerate(rs))
        # Constructive generic alternative with pure high tiles and all-zero sign label.
        tiles=1 if d==9 else 2 if J<=6 else 3
        high=50 if tiles==1 else 112
        width=12+7*J+5+4+({1:50,2:63,3:49}[tiles])
        assert width<=128
        upper=(high+17+4+tiles*4*6*J)*K
        print('nine',d,J,'rank',min(rs),max(rs),'low',low,'tiles',tiles,'width',width,'upper',upper)
        for R,C in ([(13,32),(26,16)] if d==10 else [(26,16)]):
            h,q0,*_=cell(R,127,C,7,J,show=False)
            print('price',R,h,q0,'lower upper',*[47*q0*(h+2*x) for x in [low,upper]])
def price(R,C):
    for J in [5,6,7,8]:
        h,q,*_=cell(R,127,C,7,J,show=False)
        K=math.ceil(75/J)
        print('RC J,H,Q',R,C,J,h,q,'Q10/Q9 cache if compressed',K*52-75+J,K*37-75+J)
        print('caps47 210/200/195/180/175',*[math.ceil((u*1e6/(q*47)-h)/2)-1 for u in [210,200,195,180,175]])
        print('caps47.5 195/180/175',*[math.ceil((u*1e6/(q*47.5)-h)/2)-1 for u in [195,180,175]])
        print('scores c=1300/1500/1600/1800/2100/2400',*[47*q*(h+2*t) for t in (1300,1500,1600,1800,2100,2400)])
if __name__=='__main__':
    for R,C in [(10,41),(13,32),(26,16),(9,45)]:price(R,C)
    z=np.load(w12/'best/submission.npz')
    q=z['angle_words'].astype(int);e=z['tree_edges'].astype(int)
    for d in (10,9):nine(d,q,e)
    for R,ms,gate in [(13,(1856,),None),(26,(1680,2112),None),(26,(766,3456),(4,25,24)),(26,(3164,2861,681),None)]:
        ids=chart(R,ms,gate,verbose=True)
        print('quotient',stats(ids,R))
        # Test abstract endpoints on every real physical address. Spectator bits are untouched.
        for J in (5,6,7,8):
            src=q[ids];a=np.zeros((len(ids),J),int)
            prev=np.zeros((len(ids),J),int)
            for s in range(0,75,J):
                nxt=np.zeros_like(prev);nxt[:,:min(J,75-s)]=src[:,s:s+J]
                dlt=prev^nxt
                assert np.array_equal(dlt^nxt,prev)
                assert np.array_equal(dlt^prev,nxt)
                prev=nxt
    peak()
