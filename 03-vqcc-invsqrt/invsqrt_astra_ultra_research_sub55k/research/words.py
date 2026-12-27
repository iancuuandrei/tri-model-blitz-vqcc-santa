# SPDX-License-Identifier: Apache-2.0
"""Reference table produced by the #69 source, matched to native phases before reuse."""
from common import *
sys.path.insert(0,str(BASE/'r69'))
from oracle import config
from numeric import main, M
from folded import correction
from exception import adjust_pre_div2,offset
from router import observable
DT=np.dtype([('q','<u1'),('k','<u1'),('end','<i1'),('oct','<i1'),('D','<i4'),('P','<i4'),('U','<i4'),('Y','<i4'),('W','<u8')])
def make():
    f=BASE/'scratch/words69.bin';fw=f.with_suffix('.tmp')
    cfg=config('root');cc=correction()
    check=Check()
    with fw.open('wb') as out:
        for x in chunks(65536):
            k,q,p,d,_=adjust_pre_div2(x);u=2*p+cc[(p>>7)+2048];y,r=main(q,u)
            w=observable(y,k);o=offset(x)
            h=np.empty(len(x),dtype=DT)
            for name,col in zip(DT.names,(q,k,r,o,d,p,u,y,w)):h[name]=col
            h.tofile(out)
            phase=(w.astype(U)<<28)+(o.astype(U)<<61)
            for i,z in enumerate(cfg['delta']):phase+=(((w>>i)&1)*z).astype(U)
            check.update(x,phase)
    assert fw.stat().st_size==N*DT.itemsize
    fw.replace(f)
    d=check.result(33,1)
    assert d['phase_sha256']==json.loads((BASE/'receipts/base_r69.json').read_text())['native']['phase_sha256']
    print(d)
    write('words69',dict(check=d,sha256=sha(f),types=str(DT),table_bytes=f.stat().st_size))
def get():
    f=BASE/'scratch/words69.bin'
    if not f.exists():make()
    assert f.stat().st_size==N*DT.itemsize
    return np.memmap(f,mode='r',dtype=DT,shape=(N,))
def care():
    w=get()
    q=w['q'].astype(I)&127
    y=w['Y'].astype(I)
    mn=np.full(128,1<<30,I);mx=np.zeros(128,I)
    np.minimum.at(mn,q,y); np.maximum.at(mx,q,y)
    print('span',int((mx-mn).min()),int((mx-mn).max()))
    data={}
    for s in range(18,23):
        a=[]
        for i in range(128):
            a.extend((i,t&1,(t>>1)&1,(t>>2)&1) for t in range(int(mn[i]>>(s-2)),int(mx[i]>>(s-2))+1))
        keys={v|(h<<7):(z,o) for v,h,z,o in a}
        if len(keys)==len(a):
            support=sorted([j,z,o] for j,(z,o) in keys.items())
            (BASE/f'scratch/sign{s}.txt').write_text(''.join(f'{j} {z} {o}\n' for j,z,o in support))
        print(s,len(a),len(keys),len(a)-len(keys))
        data[str(s)]=dict(n=len(a),keys=len(keys),conflicts=len(a)-len(keys),tuples=a)
    write('release_basis',dict(mins=mn.tolist(),maxs=mx.tolist(),support=data))
if __name__=='__main__':make();care()
