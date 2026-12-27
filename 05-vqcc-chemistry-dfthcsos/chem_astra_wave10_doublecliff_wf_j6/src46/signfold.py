# SPDX-License-Identifier: Apache-2.0
"""Center each word on zero by recursively propagating subtree signs."""
from rank import *
from compile import Writer,hashfile,archive
from compress46 import alternative
from dictionary import plan
import json
import prove
def fold(q,E,b):
    half=1<<(b-1)
    sign=np.zeros((len(q),n),dtype=np.int64)
    z=q.copy()
    for k in reversed(range(n-1)):
        p,r=E[k]
        a=sign[:,p];c=sign[:,r]
        h=(q[:,k]*(1-2*(a^c)))%(2*half)
        flip=(h>>(b-1))^((h>>(b-2))&1)
        z[:,k]=h^(flip*half)
        sign[:,p]=a^flip
    assert not np.any((z>>(b-1))^((z>>(b-2))&1))
    assert np.array_equal(q&1,z&1)
    return z,sign[:,0]
def go(src,dst):
    data=dict(np.load(src+'.npz',allow_pickle=False))
    E=data['tree_edges'];b=int(data['brot']);q=data['angle_words']
    z,s=fold(q,E,b)
    ori=math.reconstruct_u_vectors(q/(1<<(b-1)),E)
    new=math.reconstruct_u_vectors(z/(1<<(b-1)),E)
    err=float(abs(new-(1-2*s[:,None])*ori).max())
    assert err<1.e-13
    data['angle_words']=z;data['U']=new[76:].reshape(data['U'].shape)
    rec=dict(src=src,rank_before=ranks(q,b),rank_after=ranks(z,b),max_deviation=err,changed=int((q!=z).sum()),
            negative=int(s.sum()),lsb_preserved=True,two_most_significant_bits_equal=True)
    np.savez(dst+'-measured.npz',**data)
    Path(dst+'-gauge.json').write_text(json.dumps(rec,indent=2))
    print('gauge',dst,rec,flush=True)
def compile_signed():
    name='signed46'
    go('h3a-v46-measured',name)
    p=Path(name);p.mkdir(exist_ok=True)
    (p/'submission.npz').write_bytes(Path(name+'-measured.npz').read_bytes())
    z=np.load(p/'submission.npz',allow_pickle=False)['angle_words']
    rows=[]
    for k,d in enumerate(deltas(z)):
        terms,r,vals=plan(d,8,3,717+k*139)
        for t in range(12):
            try:
                base,events,stats=alternative(155,11,8,3,terms,6411+601*k+t)
                break
            except ValueError as ex:print('retry',k,t,ex,flush=True)
        else:raise ValueError(k)
        w=Writer(11,8,3,155)
        buf=w.emit(base,events,vals,terms)
        file=p/f'angle_k_{k}.kmb'
        file.write_bytes(buf)
        row=dict(k=k,selector='3+8',ccx=w.ccx,rank=r,hmr=w.meas,ops=len(w.lines),qubits=int.from_bytes(buf[20:24],'little'),
            pairs=len(terms),attempt=t,sha256=hashfile(file),**stats)
        rows.append(row)
        print(k,row['ccx'],t,flush=True)
    ccx=sum(v['ccx'] for v in rows)
    Path(name+'.compile.json').write_text(json.dumps(dict(loaders=rows,ccx=ccx,rank=sum(v['rank'] for v in rows)),indent=2))
    archive(name+'.zip',[(f,f.name) for f in p.iterdir()])
    print('signed',ccx,hashfile(name+'.zip'),flush=True)
    prove.run(name)
if __name__=='__main__':
    if len(sys.argv)>1:go(*sys.argv[1:])
    else:compile_signed()
