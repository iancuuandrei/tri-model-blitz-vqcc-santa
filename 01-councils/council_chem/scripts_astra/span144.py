"""Actual 65 upper-plane product columns, 79 pure dimensions. No random basis or assumed rank."""
from piggy2 import *
def run():
    q,e,w,h=get()
    d=np.vstack([np.zeros((76,75),int),alloc(h,.10)])[:1024]
    scores=np.vstack([np.full((76,75),1e5),h])[:1024]
    z,_=gauge(q[:1024],e,8,4)
    bad=np.zeros((2,5),int);n=np.zeros(5,int); ranks=[]
    for k in range(1,9):
        x=z[:,8*k:8*k+8]^z[:,8*k-8:8*k]
        p=pure(1024,4)
        for t in range(8):
            p.extend(factor(((x[:,t]>>5)&1).astype(np.uint8),4,split=(t==0)))
        F=[packed(np.stack(a,axis=1)) for a in (p[:79],p)]
        for t in range(8):
            edge=8*k+t
            for b in range(5):
                goal=((x[:,t]>>b)&1).astype(np.uint8)
                care=d[:,edge]<=b
                n[b]+=int(care.sum())
                for j,u in enumerate(F):
                    pred,r=interp(u,goal,1e8*care+scores[:,edge])
                    bad[j,b]+=int(((pred^goal)&care).sum())
                    if j==1 and not t and not b:ranks.append((len(p),r))
    print('full words expected as previous state, 8 middle followers. independent probe per transition.')
    print('dimensions',ranks,'cares',n,'bad by basis',bad,'overall',bad.sum(1),n.sum())
    peak()
if __name__=='__main__':run()
