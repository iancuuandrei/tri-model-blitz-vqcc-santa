"""Audit supplied candidate archives against the untouched score package."""
import numpy as np, json, sys, hashlib, dataclasses, gc
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
import dfthcsos.verify as v
from dfthcsos.scoreinfra import dfthc_math as dm
from dfthcsos.scoreinfra.reference import load_factorization, load_fixed_shifts
root=Path('inputs')
out={}
ref=None
for p in sorted(root.glob('*.npz'),key=lambda p:'rank426' not in p.name):
    if ref is None:
        i=v.load_inputs(p)
        ref=i.ref
    else:
        params=load_factorization(p)
        params.update(load_fixed_shifts())
        i=v.SubmissionInputs(p,params,ref,*v.native_inputs(params),v.UPPER_ENERGY)
    with np.load(p,allow_pickle=False) as f:
        words,edges=f['angle_words'],f['tree_edges']
        err=float(np.abs(dm.reconstruct_u_vectors(words/64.,edges)[76:].reshape(f['U'].shape)-f['U']).max())
    m=v.evaluate_words(i,words,edges,7)
    h=v.heuristic_costs(76,*i.w.shape,7)
    js={}
    for j in range(1,17):
        q=h['persistent_qubits']+7*j+max(h['temporary_qubits'],128-11-7*j)
        js[j]={'Q':q,'K':(74+j)//j,'scratch':128-11-7*j,'limit_ccx_pass':{str(t):int(np.ceil((t/m['lambda_eff']/q-h['toffoli'])/2)-1) for t in (245000000,243730000,235000000)}}
    out[p.name]=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),shape=i.w.shape,addresses=i.num_vectors,
        metrics=m,passes_accuracy=v.passes_accuracy(m),max_du=err,heuristic=h,layouts=js)
    print(p.name,m,'max_du',err,'pass',v.passes_accuracy(m),'j5',js[5],h,flush=True)
    Path('logs/chemistry.json').write_text(json.dumps(out,indent=2,default=lambda x:x.item())+'\n')
    del i
    gc.collect()
