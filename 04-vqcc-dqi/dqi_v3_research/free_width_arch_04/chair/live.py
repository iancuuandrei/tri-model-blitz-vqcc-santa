# SPDX-License-Identifier: Apache-2.0
"""Full inputs to two three-step circuits. One 71-word live packet per case."""
from local4 import *
def live(m):
    return np.load(HERE4/'tmp'/('live'+str(m)+'.npy'),allow_pickle=False,mmap_mode='r')
def fill(src,store,offset):
    for pos,s in pieces(src,4096):
        w=blank(71,s.shape[1]);lev=np.zeros(s.shape[1],np.int32)
        for ids,_,d,_,q,e in packets(s):
            w[:,ids]=ag.encode(d,q,e);lev[ids]=len(q)
        for m in store:
            # Occupied off-branch dummy packet. d[0] at m=18 is always 1.
            target=store[m][offset+pos:offset+pos+s.shape[1]]
            target[:,1:]=s.T
            target[:,0]=1 if m==18 else s[0]
        for m in range(29):
            ix=np.flatnonzero(lev==m)
            if not len(ix):continue
            if m in store:store[m][pos+offset+ix]=w[:,ix].T
            if m==28:break
            d,q,e=ag.decode(w[:,ix],m)
            for t,sel in groups(first(e)):
                if t>=35-m:continue
                h=t+1;J=ix[sel]
                w[:,J]=ag.encode(*ag.forward(d[:,sel],q[:,sel],e[:,sel],h));lev[J]+=h
def main():
    src=source()
    store={m:np.zeros((103078,71),np.uint16) for m in (18,28)}
    fill(extras(),store,102414);fill(src[-14:],store,102400);fill(src[:102400],store,0)
    reports={}
    for m,w in store.items():
        dest=HERE4/'tmp'/('live'+str(m)+'.npy')
        if dest.exists():eq(live(m),w)
        else:np.save(dest,w,allow_pickle=False)
        for pos,z in pieces(w,4096):
            sel=fixture(m)[pos:pos+z.shape[1],0]>0
            d,q,e=ag.decode(z[:,sel],m)
            if m==18:assert (z[0]==1).all()
            eq(e[6:8],fixture(m)[pos:pos+z.shape[1]][sel,15:17].T)
        reports[m]=dict(sha=sha(w),size=list(w.shape))
    print('VERIFIED',reports)
    done4('live',dict(data=reports),dict(net_saving=None,build=False))
if __name__=='__main__':main()
