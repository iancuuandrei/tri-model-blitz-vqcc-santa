from pathlib import Path
import numpy as np
import json, tempfile, subprocess, hashlib
d=Path(__file__).resolve().parent
cfg=json.loads((d/'int5.json').read_bytes())
assert cfg['d_xor_codes']==[1,3] and cfg['entrance']==1158 and cfg['exit']==4385
with tempfile.TemporaryDirectory(dir=d)as name:
    p=Path(name)
    exe=p/'test.exe'
    subprocess.run(['g++','-O3','-std=c++17',str(d/'check5.cpp'),'-o',str(exe)],check=True)
    np.array(cfg['full']['delta'],np.int64).tofile(p/'coeff')
    if not (d/'ref.npz').exists():
        from implicit import reference,N
        g,t=reference(np.arange(1,N+1))
        np.savez(d/'ref.npz',g=g,t=t)
    a=np.load(d/'ref.npz')
    np.column_stack((a['g'],a['t'].astype(np.uint64))).tofile(p/'ref')
    results=p/'data.bin'
    info=json.loads(subprocess.check_output([str(exe),str(p/'coeff'),str(p/'ref'),str(results)]))
    print(info,flush=True)
    assert info['failures']==0 and info['margin']==cfg['full']['margin'] and info['worst_x']==cfg['full']['worst_x']
    assert info['high_alias']==cfg['k9_alias']
    rows=np.fromfile(results,dtype=np.int32).reshape(-1,6)
    assert len(rows)==3133452
    info['data_sha256']=hashlib.sha256(rows.tobytes()).hexdigest()
    np.save(d/'state5.npy',rows)
    (d/'check5.json').write_text(json.dumps(info,indent=2)+'\n')

