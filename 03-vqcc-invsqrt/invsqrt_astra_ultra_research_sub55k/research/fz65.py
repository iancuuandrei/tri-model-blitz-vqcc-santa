# SPDX-License-Identifier: Apache-2.0
"""Counterexamples and search inputs for the lower fractional bits of continued root."""
from common import *
sys.path.insert(0,str(BASE/'work/cube3'))
import core
from numeric import M
from norm_root import SMALL_N
from exception import adjust_pre_div2,offset
from folded import correction
from idle import TAPS
fmt=np.dtype([('v','i4'),('root','i4'),('D','i4'),('org','i4'),('P','i4'),('k','u1'),('q','u1'),('oct','i1'),('pad','i1')])
def make():
    f=BASE/'scratch/fz65.bin'
    if f.exists():
        assert f.stat().st_size==N*fmt.itemsize and sha(f)==json.loads((BASE/'receipts/fz_prep.json').read_text())['sha256']
        return
    a=f.with_suffix('.partial')
    prev=np.memmap(BASE/'scratch/words69.bin',dtype=np.dtype([('q','<u1'),('k','<u1'),('end','<i1'),('oct','<i1'),('D','<i4'),('P','<i4'),('U','<i4'),('Y','<i4'),('W','<u8')]),mode='r')
    with a.open('xb') as out:
        for x in chunks(65536):
            xx=x.copy()
            if x[0]==1:xx[:3]=SMALL_N
            k,n,q,r=M.norm_root(xx)
            s,v=M.div1(q,r,6)
            root=(q<<7)+sum((1-s[j])<<(7-j) for j in range(1,8))
            z=prev[x-1];d=z['D'].astype(I);org=d^np.maximum(z['k'].astype(I)-7,0)
            if x[0]==1:org[:4]=M.div2_dividend(M.div1(q[:4],r[:4])[0],k[:4]*0)
            assert np.all((((~root)&127)^64)==((org>>11)&127))
            group=np.zeros(len(x),dtype=fmt)
            for key,arr in zip(fmt.names,(v,root,d,org,z['P'],z['k'],z['q'],z['oct'])):group[key]=arr
            group.tofile(out)
    assert a.stat().st_size==N*fmt.itemsize
    a.replace(f)
    write('fz_prep',dict(rows=N,sha256=sha(f),itemsize=fmt.itemsize))
def data():
    make()
    return np.memmap(BASE/'scratch/fz65.bin',mode='r',dtype=fmt)
def config():
    info=json.loads((BASE/'receipts/cube3_basis.json').read_text())['model']
    labels=['const','v','k','seed','init']+['orient'+str(i) for i in [16,15,14]]+['post'+str(i) for i in range(16,0,-1)]
    assert not set(TAPS)-set(labels)
    masks=np.array([sum(1<<j for j in TAPS.get(k,[]))for k in labels],np.int32)
    path=BASE/'scratch/fz_config.bin'
    inp=np.array(info['fit']['mods'],I).tobytes()+correction().astype('i4').tobytes()+masks.tobytes()
    if not path.exists():path.write_bytes(inp)
    else:assert path.read_bytes()==inp
    print(masks,len(inp))
if __name__=='__main__':config();make();print(peak())
