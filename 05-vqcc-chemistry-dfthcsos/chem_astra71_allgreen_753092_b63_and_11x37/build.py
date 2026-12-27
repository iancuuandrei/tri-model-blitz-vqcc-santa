"""Deterministic CPU compiler. Input is a numerical archive, never a circuit."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[name]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
import zipfile,io,time,argparse,hashlib
from synth import *
from packet import emit
from audit import parse,check,endpoints
DIGEST="69ab3a558ade8efbfd1881d5fa4bbf5a52a28a9a10418ea8e4100eaa6c819b5f"
def save(path):
    zi=zipfile.ZipInfo(path,(2026,1,1,0,0,0))
    zi.create_system=3;zi.external_attr=0o100644<<16
    return zi
def writezip(path,files):
    with zipfile.ZipFile(path,'w') as z:
        for n,b in files.items():z.writestr(save(n),b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
def numerical_archive(t):
    # Match the Windows NumPy 2.5.5 archive on Linux too, including the
    # creator-OS byte and the ZIP64 local headers.
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        for key,data in t.items():
            entry=zipfile.ZipInfo(key+".npy")
            entry.create_system=0
            with z.open(entry,"w",force_zip64=True) as f:
                np.lib.format.write_array(f,np.asarray(data),allow_pickle=False)
    return buf.getvalue()
def assemble(path,out):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==DIGEST
    t=load(path)
    order=list(range(75));order[2],order[3]=3,2
    old=t["angle_words"];edges=t["tree_edges"]
    q,tags=gauge(old[:,order],edges[order])
    err=float(np.max(np.abs(trace(old,edges)-trace(q,edges[order]))))
    assert err<1e-14
    t['angle_words']=q;t['tree_edges']=edges[order]
    files={'submission.npz':numerical_archive(t)}
    recipe=json.loads(Path(__file__).with_name('recipe.json').read_text())
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    for k in range(15):
        t0=time.time();options=recipe[str(k)]
        g=grid(q,k,7)
        p=choose_planes(g,options['plane_seed'],130)
        scr=schedule(g,p,tags,k,**options['schedule'])
        raw=emit(scr)
        rec=check(*parse(raw),endpoints(q,k),True)
        a=scr['info']
        assert rec['ccx']==a['high']+a['writes']+a['low']
        records.append(dict(k=k,**rec,**a,sha256=hashlib.sha256(raw).hexdigest(),
                    from_words=[(k-1)*5,k*5-1] if k else None,to_words=[k*5,k*5+4]))
        files[f'angle_k_{k}.kmb']=raw
        print(k,rec['ccx'],a,round(time.time()-t0,2),flush=True)
    ledger=dict(source_sha256=DIGEST,submission_npz_sha256=hashlib.sha256(files['submission.npz']).hexdigest(),
       word_sha256=hashlib.sha256(q.tobytes()).hexdigest(),order=order,
       ccx_per_pass=sum(r['ccx'] for r in records),J=5,width=max(r['width'] for r in records),loaders=records)
    writezip(out/'best.zip',files)
    (out/'loader_costs.json').write_bytes((json.dumps(ledger,indent=2)+'\n').encode())
    print('CCX per pass',ledger['ccx_per_pass'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--input',type=Path,default=Path('inputs/submission_v3.npz'))
    a.add_argument('--out',type=Path,default=Path('release'))
    args=a.parse_args();assemble(args.input,args.out)
