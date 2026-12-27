# SPDX-License-Identifier: Apache-2.0
"""Wave 12 deterministic compilation from structured numerical parameters.
All gates, fans, covers, control expressions, phases, and layouts are generated
from the table. No compiled circuit is read by the synthesis code.
"""
from nine import labels,solution,plant,mapping
from loader import *
import chainproof,kmb,struct
def read(path):
    with np.load(path,allow_pickle=False) as f:
        x={k:f[k] for k in f.files}
    assert int(x['brot'])==7
    a=x['angle_words']
    assert np.isfinite(a).all() and (a==np.rint(a)).all() and 0<=a.min()<=a.max()<128
    x['angle_words']=a.astype(np.int64)
    assert np.max(abs(decode(x['angle_words'],x['tree_edges'])[76:].reshape(x['U'].shape)-x['U']))<1e-13
    return x
def normalize(z,path):
    out={k:np.asarray(v,dtype='<i8' if k=='tree_edges' else '<f8',order='C') for k,v in sorted(z.items())}
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(path,**out)
    with np.load(path,allow_pickle=False) as f:
        assert all(f[k].dtype.str==('<i8' if k=='tree_edges' else '<f8') for k in f.files)
def prepare(src,mode,file):
    if mode=='strict':
        z,info=gauge(src,6,'fold')
        print('fold',info,flush=True)
    else:
        z=read(src+'.npz');q=z['angle_words']
        assert mode=='seq'
        v,G=labels(len(q),5)
        z=plant(z,5,v)
    normalize(z,file)
def build(file,dst,mode,limit=0):
    root=Path(dst);root.mkdir(exist_ok=True)
    assert not list(root.iterdir()),'Output must be an empty folder'
    target=root/'submission.npz'
    target.write_bytes(Path(file).read_bytes())
    z=read(target);q=z['angle_words']
    A=len(q)
    if mode=='seq':
        J=5;v,G=labels(A,J)
        assert np.array_equal((q>>6)^((q>>5)&1),v[:,np.arange(75)%J])
    else:
        assert mode=='strict'
        J=6
    rows=[]
    for k,d in enumerate(deltas(q,J)):
        if limit and k>=limit:break
        start=time.monotonic()
        if mode=='strict' or k==0:
            row,buf=synth(d,k,3)
        else:
            for rep in range(10):
                try:
                    row,buf=solution(d,k,G,14,50231+100*k+rep,500000)
                    break
                except ValueError as ex:print('retry',k,rep,ex,flush=True)
            else:raise RuntimeError('No valid control synthesis')
        path=root/f'angle_k_{k}.kmb';path.write_bytes(buf)
        _,nq,nb,_=struct.unpack_from('<IIII',buf,16)
        assert nq==row['qubits']<=128 and max(nq,nb)<=699049
        row.update(nbits=nb,max_id=max(nq,nb)-1)
        c=kmb.Circuit.from_file(path,11,7,J)
        gates=prove.parse(c)
        if mode=='seq':
            src=cols(q[:,(k-1)*J:k*J],7) if k else [0]*(J*7)
            goal=cols(q[:,k*J:(k+1)*J],7)
            for x,y in [(src,goal),(goal,src)]:
                assert chainproof.simulate(gates,A,x,y,nq)[0]==row['ccx']
        else:assert prove.simulate(gates,A,cols(d,7),nq)[0]==row['ccx']
        rows.append(row)
        print(k,row,'elapsed',round(time.monotonic()-start,2),flush=True)
        Path(dst+'.compile.json').write_text(json.dumps(dict(mode=mode,J=J,loaders=rows,ccx=sum(h['ccx'] for h in rows)),indent=2))
    if limit:return
    assert len(list(root.iterdir()))==len(rows)+1
    archive(dst+'.zip',[(p,p.name) for p in root.iterdir()])
    print('cost',dst,sum(r['ccx']for r in rows),hashfile(dst+'.zip'),flush=True)
    (chainproof if mode=='seq' else prove).run(dst)
if __name__=='__main__':
    method,src,dst,mode,*other=sys.argv[1:]
    if method=='fit':
        file=dst+'.params.npz';prepare(src,mode,file)
    elif method=='rebuild':file=src
    else:raise ValueError(method)
    build(file,dst,mode,int(other[0]) if other else 0)

