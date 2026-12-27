# SPDX-License-Identifier: Apache-2.0
"""Re-synthesize from the numerical input and scalar random seeds only."""
from pathlib import Path
import os,sys,subprocess,hashlib,json
import concurrent.futures as cf
from build38 import compile_one
def run(*a):
    print('running',*a,flush=True)
    subprocess.run(a,check=True)
def native():
    args=list(zip('inherited/cuts subalgebra narrow finish pad relation solve_47_walsh discover_47_spaces avx_proof rank_completion'.split(),
                  'cuts.so subalgebra.so libnarrow.so libfinish.so libpad.so relation.exe walsh.dll discover.dll avx_proof.exe complete.dll'.split()))
    with cf.ThreadPoolExecutor(3) as pool:list(pool.map(compile_one,args))
def selected():
    from discover import Dataset,Random,candidate,check,deadmask,CODED
    from material import compile_folder
    import numpy as np
    # Scalar winning seeds from the search. No operations, product choices,
    # label assignments, projections or subspaces are serialized as inputs.
    recipes=json.loads(Path('selection.json').read_text())
    root=Path('better');root.mkdir(exist_ok=True)
    z=dict(np.load('inherited/guarded.npz'));w=z['angle_words'];orig=w.copy()
    dead=deadmask(w,z['tree_edges'])
    for k in CODED:
        both=dead.copy()
        if k-1 not in CODED:both[:,5*k:5*k+5]|=dead[:,5*k-5:5*k]
        t=Dataset(w,k,both);check(t)
        seed=recipes[str(k)]
        rng=Random(seed);V=t.parity(rng)
        hit=candidate(t,rng,V,seed)
        assert hit
        for a,f in hit['edits']:
            while f:
                i=(f&-f).bit_length()-1;f&=f-1
                j=5*k+i//7
                if not dead[a,j]:
                    assert k-1 not in CODED and dead[a,j-5]
                    j-=5
                w[a,j]^=1<<(i%7)
        (root/f'cover{k}.json').write_text(json.dumps(hit)+'\n')
    assert not ((w!=orig)&~dead).any()
    np.savez(root/'factor.npz',**z)
    compile_folder(root)
def compare(d,reference):
    receipt=json.loads(Path(reference).read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    files={p.name:sha(p) for p in Path(d).iterdir()if p.is_file()}
    assert len(files)==16 and files==receipt['sha256']
    import zipfile
    with zipfile.ZipFile(d+'.zip','w') as archive:
        for i in [*range(15),None]:
            p=Path(d)/('submission.npz' if i is None else f'angle_k_{i}.kmb')
            q=zipfile.ZipInfo('dfthcsos/'+p.name,(2026,12,25,0,0,0))
            q.compress_type=zipfile.ZIP_DEFLATED;q.external_attr=0o100644<<16
            archive.writestr(q,p.read_bytes())
    summary=dict(files=files,matched_members=16,zip_sha256=sha(Path(d+'.zip')),expected_zip_sha256=receipt['zip_sha256'])
    Path('rebuild.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Verified all 16 members',summary['zip_sha256'])
if __name__=='__main__':
    os.environ.update(TEMP=os.getcwd(),TMP=os.getcwd(),OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    if 'compare' in sys.argv:compare('rebuilt',sys.argv[-1]);sys.exit()
    assert __debug__ and sys.platform=='win32'
    if 'ready' not in sys.argv:native()
    if 'control' in sys.argv:
        if 'full' in sys.argv:run(sys.executable,'-u','search.py','better','14')
        else:selected()
        chosen='better'
    else:
        run(sys.executable,'-u','stratified.py','lab','6')
        chosen='lab'
    run(sys.executable,'audit_inputs.py',chosen)
    run(sys.executable,'-u','all38.py',chosen+'/factor.npz','lab38')
    run('wsl.exe','-d','Ubuntu','--','bash','serialize.sh',chosen+'/factor.npz','rebuilt',chosen,'lab38')
    with open('rebuilt.avx.json','w') as f:subprocess.run(['./avx_proof.exe','rebuilt.proof_inputs'],stdout=f,check=True)
    if Path('final.receipt.json').is_file():compare('rebuilt','final.receipt.json')
