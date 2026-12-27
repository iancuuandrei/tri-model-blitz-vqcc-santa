# SPDX-License-Identifier: Apache-2.0
"""Build a seven-bit 1,219-row table. No circuit or synthesis plan is an input."""
from pathlib import Path
import numpy as np
import json,os,sys,hashlib
import native
def run(table,name,use38=False):
    if not __debug__:raise RuntimeError('Assertions required')
    source=Path(table).resolve(strict=True)
    data=np.load(source,allow_pickle=False)
    w=data['angle_words']
    assert w.shape==(1219,75) and w.min()>=0 and w.max()<64 and int(data['brot'])==7
    assert data['tree_edges'].shape==(75,2)
    if name!='diagnostic':
        path=source.with_name(source.stem+'.json')
        metric=json.loads(path.read_text())
        assert metric['npz_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
        assert metric['pass_metrics'] and max(metric['error_1'],metric['error_2'])<.0199
        assert metric['lambda_eff']<=46.95
    base=Path('work_'+name);base.mkdir()
    os.environ.update(TEMP=os.getcwd(),TMP=os.getcwd(),PYTHONDONTWRITEBYTECODE='1')
    dirs=[]
    if '--built' not in sys.argv:
        for f in ('cuts','discover_47_spaces','solve_47_walsh'):
            native.compile_one(f)
    from linear import deadmask
    from generic import run as generate
    from emit import compile_folder
    from archive import package
    from verify_all import run as verify
    dead=deadmask(w,data['tree_edges'])
    print('zero incoming amplitude',int(dead.sum()),'of',int(w.size),flush=True)
    # Complete the partial bank and solve all mixed matrices for the actual new rows.
    dirs.append(base/'bank47')
    generate(source,dirs[0])
    if use38:
        from all38 import worker
        for f in ('relation','subalgebra','finish','narrow','pad'):
            native.compile_one(f)
        dest=base/'bank38';dest.mkdir()
        dirs.append(dest)
        for k in range(15):
            try:worker((source,dest,k))
            except ValueError:print('no 3+8 improvement',k,flush=True)
    compile_folder(source,dirs,name)
    assert all(np.array_equal(a,np.load(Path(name)/'submission.npz')[k]) for k,a in data.items())
    receipt=package(name)
    negative=verify(name)
    assert negative['mutations_rejected']==240
    Path(name+'.negative.json').write_text(json.dumps(negative,indent=2)+'\n')
    print(receipt['per_k'],receipt['ccx_pass'],receipt['max_qubits'],flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],'--bank38' in sys.argv)
