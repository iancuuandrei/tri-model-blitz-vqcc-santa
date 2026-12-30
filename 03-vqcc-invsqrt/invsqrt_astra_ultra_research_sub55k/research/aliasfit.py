# SPDX-License-Identifier: Apache-2.0
"""Regenerate both saturation decoders after the low quotient substitution."""
from wildleaf import *
from wildpivot import *
import postmux
def prepare(id=21):
    r=terms(1)[:255].copy();assert r['x'][3]==4
    h=np.fromfile('scratch/wild_key11.bin','<i4',4096,offset=264)
    r['P'][3]=261119
    r['D'][3]=131069
    r['q'][3]=128;r['U'][3]=522238+h[4087];r['oct'][3]=0
    assert r['U'][3]==524275
    f=BASE/f'scratch/wca{id}.bin'
    if f.exists():assert f.read_bytes()==r.tobytes()
    else:f.write_bytes(r.tobytes())
    X=lines(id)
    rec=read('wpre1')['records'];valid=[]
    for h,l,a,b,s,t in rec:
        H=val(X,l)^(val(X,a)&val(X,b))
        if (H&((1<<63)-1))!=((1<<63)-1)^(4095<<3):continue
        if val(X,s)&val(X,t)&~H!=4095<<3:continue
        valid.append((H.bit_count(),l,a,b,s,t))
    print('pre',len(valid),'of',len(rec),'first',valid[:1],flush=True)
    label=f'wpre{id}';src=BASE/f'scratch/{label}_order.txt'
    assert valid
    if not src.exists():
        with src.open('x') as out:
            for v in valid:print(*v,file=out)
    write(label,dict(records=valid,derived_from='wpre1',panel=sha(f),ordered=sha(src)))
    hit=BASE/f'receipts/{label}_hit.json'
    if not hit.exists():h1(id,0,min(6,len(valid)),39,22)
    if not hit.exists():h1(id,0,min(8,len(valid)),42,23)
    info=read('wvs1');name='alias21'
    if not (BASE/f'receipts/{name}.json').exists():write(name,dict(winner=info['winner'],reference='wvs1',class_change=4))
    a=postmux.table
    postmux.table=lambda:r
    failed=True
    if not (BASE/f'receipts/stump65_{name}.json').exists():
        postmux.go(name,16,30)
    postmux.table=a
if __name__=='__main__':prepare()
