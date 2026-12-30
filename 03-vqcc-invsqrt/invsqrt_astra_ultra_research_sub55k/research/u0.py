# SPDX-License-Identifier: Apache-2.0
"""Change the final HO parity by a reversible affine combination of other live lines."""
from dlast import *
from dlast_lp import columns
from prefix import solve
def allbits(h):
    u=h['U'].astype(I)&0xfffff
    k=np.minimum(h['k'],7).astype(I)
    return (u>>1)|((h['q'].astype(I)&127)<<19)|(k<<26)|(1<<29)
def tables():
    path=BASE/'scratch/Ualt.bin';dt=np.dtype([('W0','<u8'),('W1','<u8'),('bits','<u4'),('s0','<i8'),('s1','<i8')])
    w=get()
    if not path.exists():
        a=path.with_suffix('.tmp')
        cert=json.loads((BASE/'receipts/phase_stream_candidates.json').read_text())['full_checks']['y0^k0^k1']
        mod=cert['mods'][:];mod[0]-=1<<28
        with a.open('wb') as out:
            for x in chunks(65536):
                h=w[x-1];t=np.empty(len(x),dtype=dt)
                q=h['q'].astype(I);k=h['k'].astype(I)
                t['bits']=allbits(h)
                for flip in range(2):
                    y,r=main(q,h['U'].astype(I)^flip)
                    assert np.all(y>=1<<25) and np.all(y<1<<26)
                    W=route(y,k).astype(U);t['W'+str(flip)]=W
                    t['s'+str(flip)]=refs()[x-1,1].view(I)-np.abs(err(w,W,x)+subset_sum(W,mod))
                t.tofile(out)
        a.replace(path)
    return np.memmap(path,mode='r',dtype=dt,shape=(N,))
def report():
    w=get();t=tables()
    assert t['s0'].min()==61576744
    data={}
    for m in (-100000000,-50000000,-10000000,0,10000000,20000000,30000000,40000000,50000000,60000000,61576745,70000000,80000000,100000000):
        z0,z1=[np.flatnonzero(t['s'+str(j)]<m) for j in (0,1)]
        b=t['bits'][z1].tolist()+[int(t['bits'][r])|1<<30 for r in z0]
        rs={}
        for q in b:
            while q:
                p=q.bit_length()
                if p not in rs:rs[p]=q;break
                q^=rs[p]
        data[m]=dict(forced1=len(z0),forced0=len(z1),rank=len(rs),overlap=int(np.sum(t['s0'][z1]<m)),dual_worst=int(np.maximum(t['s0'][z1],t['s1'][z1]).min()))
        print(m,len(z0),len(z1),len(rs),data[m]['overlap'],flush=True)
    write('u0_response',dict(margin_profile=data,N=N))
if __name__=='__main__':report()
