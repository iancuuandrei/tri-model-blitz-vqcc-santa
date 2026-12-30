# SPDX-License-Identifier: Apache-2.0
"""Store old-to-new transitions for testing rewrites which move the
calculation across the left subtree. Only the original input is free."""
from local4 import *
def build(src,base,bank):
    for pos,s in pieces(src,4096):
        w=blank(71,s.shape[1]);lev=np.zeros(s.shape[1],np.int32)
        for ids,_,d,_,q,e in packets(s):
            w[:,ids]=ag.encode(d,q,e);lev[ids]=len(q)
        for m in bank:
            bank[m][base+pos:base+pos+s.shape[1],1:]=s[:69].T
        for m in range(29):
            ix=np.flatnonzero(lev==m)
            if not len(ix):continue
            d,q,e=ag.decode(w[:,ix],m)
            if m in bank:
                idx=np.arange(len(ix));a,b,y=d,q,e[:8];headers=[]
                for j in range(3):
                    live=y[0]!=0
                    idx=idx[live]
                    if not len(idx):break
                    headers=[v[:,live] for v in headers]
                    a,b,y=ag.forward(a[:,live],b[:,live],y[:,live],1)
                    headers.extend([a[:8],y])
                if len(idx):
                    d1,e1,d2,e2,d3,e3=headers
                    ar=np.vstack((homogeneous(len(idx)),d[:8,idx],q[:8,idx],e[:8,idx],
                        d1,e1,d2,e2,d3,e3,d[8:12,idx],q[8:12,idx],e[8:9,idx]))
                    assert len(ar)==70
                    bank[m][base+pos+ix[idx]]=ar.T
            if m==28:continue
            for t,sel in groups(first(e)):
                if t>=35-m:continue
                h=t+1;J=ix[sel]
                w[:,J]=ag.encode(*ag.forward(d[:,sel],q[:,sel],e[:,sel],h));lev[J]+=h
def windows(x):
    return dict(flag=x[0]!=0,d=x[1:9],q=x[9:17],e=x[17:25],a=x[25:33],p=x[33:39],b=x[39:47],
        s=x[47:51],c=x[51:59],y=x[59:61],aux=x[61:])
def data(m):
    return np.load(HERE4/'tmp'/('stream'+str(m)+'.npy'),allow_pickle=False,mmap_mode='r')
def main():
    src=source()
    store={m:np.zeros((103078,70),np.uint16) for m in (18,28)}
    build(extras(),102414,store);build(src[-14:],102400,store);build(src[:102400],0,store)
    result={}
    for m,ar in store.items():
        dest=HERE4/'tmp'/('stream'+str(m)+'.npy')
        x=windows(ar.T);ref=views(fixture(m).T);ok=x['flag'];eq(ok,ref['active'])
        for key,o in [('a','d1'),('b','b'),('c','a'),('y','Y'),('d','d0'),('e','H')]:
            eq(x[key][:len(ref[o]),ok],ref[o][:,ok])
        if not dest.exists():np.save(dest,ar,allow_pickle=False)
        else:eq(ar,data(m))
        result[m]=dict(sha=sha(ar),active=pop(ok))
    print('VERIFIED',result)
    done4('stream_data',dict(data=result,rows=103078),dict(net_saving=None,build=False))
if __name__=='__main__':main()
