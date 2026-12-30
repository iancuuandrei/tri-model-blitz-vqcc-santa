# SPDX-License-Identifier: Apache-2.0
"""Exact slack for each two-bit terminal choice on the new arithmetic.
All k and lower divisor columns are retained in the individual scan."""
from tail_degree import *
from dlast import route
from angle_lp import subset_sum
from collections import Counter
import itertools
def load():
    src=BASE/'scratch/trit65_cube3.bin'
    dtype=np.dtype([('W','<u8'),('e','<i8'),('y','<u4'),('k','u1'),('a','i1')])
    phase=np.memmap(src,dtype=dtype,mode='r',shape=(N,))
    t=cube_table(6)
    d=json.loads((BASE/'receipts/cube3_basis.json').read_text())['model']
    return t,phase,d
def weighted(x,t,z,V):
    # Reconstruct r5 using only final bits (U parity is known in the circuit).
    y=z['y'].astype(I);q=t['q'].astype(I);k=z['k'].astype(I)
    # The tail cut needs U0 exactly, hence the independent parity regeneration below.
    R=np.column_stack([route((y&-4)|j,k) for j in range(4)]).astype(U)
    S=np.empty(R.shape,I)
    for i,w in enumerate(R.T):
        e=((w<<28)+(z['a'].astype(U)<<61)-refs()[x-1,0]).view(I)
        S[:,i]=refs()[x-1,1].view(I)-np.abs(e+subset_sum(w,V))
    assert np.array_equal(R[np.arange(len(y)),y&3],z['W'])
    return S
def scan():
    t,z,d=load()
    result=np.full((256,4),2**62,I);fail=np.zeros_like(result)
    old=np.full(256,-1,I);cnt=np.zeros(256,I)
    path=BASE/'scratch/leafmain.bin'
    dt=np.dtype([('cell','u1'),('value','u1'),('slack','<i4',(4,))])
    with path.open('xb') as f:
        for x in chunks(65536):
            a=t[x-1];b=z[x-1]
            y=b['y'].astype(I);q=a['q'].astype(I)
            h,r=t5(q,a['U'].astype(I)^express(a,d['taps']),5)
            assert np.all(h==(y>>2))
            key=(r&31)|((q>>4&7)<<5)
            rows=weighted(x,a,b,d['fit']['mods'])
            np.minimum.at(result,key,rows);np.add.at(fail,key,(rows<0).astype(I))
            np.add.at(cnt,key,1)
            assert np.all((old[key]<0)|(old[key]==(y&3)))
            old[key]=y&3
            assert np.all(old[key]==(y&3))
            u=np.empty(len(x),dtype=dt)
            u['cell']=key;u['value']=y&3;u['slack']=np.clip(rows,-(1<<30),1<<30)
            u.tofile(f)
    active=cnt>0;assert result[np.arange(256),old].min()==61689477
    data={}
    for m in (-100,0,15,25,40,50,60,61.689477,65,75,90):
        ok=result>=round(m*1000000)
        code=(ok.astype(I)@np.array([1,2,4,8]))*active
        c1=((code&3)>0)&((code&12)>0)
        c0=((code&5)>0)&((code&10)>0)
        data[m]=dict(assignment_hist=Counter(code[active].tolist()),flex_lo=int(c0.sum()),flex_hi=int(c1.sum()),live=int(active.sum()))
        print(m,'c0,c1',int(c0.sum()),int(c1.sum()),'n',active.sum(),'hist',dict(Counter(ok[active].sum(axis=1).tolist())))
    write('leafmain',dict(N=N,counts=cnt.tolist(),minimum=result.tolist(),fail=fail.tolist(),old=old.tolist(),margins=data,cache=sha(path)))
if __name__=='__main__':scan()
