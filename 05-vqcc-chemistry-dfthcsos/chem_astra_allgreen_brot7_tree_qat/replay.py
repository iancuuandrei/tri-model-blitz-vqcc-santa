# SPDX-License-Identifier: Apache-2.0
"""Minimal independent cold replay of the selected 45 and 48 copy experiments."""
import os,sys,subprocess,hashlib,json,gc
from pathlib import Path
base=Path(__file__).resolve().parent
os.chdir(base)
os.environ.update(TEMP=str(base),TMP=str(base),CUDA_CACHE_PATH=str(base/'.cuda'),
    TORCHINDUCTOR_CACHE_DIR=str(base/'inductor'),CUBLAS_WORKSPACE_CONFIG=':4096:8',
    OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def hash_file(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def compare(files):
    path=Path('expected.json')
    expected=json.loads(path.read_text()) if path.exists() else {}
    report=Path('reproduced.json')
    hit=json.loads(report.read_text()) if report.exists() else {}
    for key in files:
        val=hash_file(key)
        ok=None if key not in expected else val==expected[key]
        print('hash',key,val,ok,flush=True)
        hit[key]=dict(sha256=val,identical=ok)
        report.write_text(json.dumps(hit,indent=2)+'\n')
        if ok is False:raise RuntimeError('numerical replay mismatch at '+key)
def inputs():
    import raw
    from dual import minimum
    import numpy as np
    raw.raw()
    with np.load('reference.npz') as f:
        D,g=minimum(f['a'],float(f['g0']),v=f['v'],steps=500)
        np.save('density.npy',D)
    compare(['reference.npz','density.npy'])
def train(variants):
    subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu','--format=csv'],check=True)
    import torch as t
    import numpy as np
    import fresh,continuous,topology,progressive,polish
    fresh.seed_run()
    compare(['fresh186.npz','fresh155.npz','fresh139.npz','fresh127.npz'])
    gc.collect();t.cuda.empty_cache()
    continuous.run()
    compare([f+'.npz' for f in ('fit48','long48','cut45','fit45','long45')])
    gc.collect();t.cuda.empty_cache()
    Z=np.load('reference.npz');M=Z['v'];D=np.load('density.npy')
    U,W=fresh.loadvw('long45')
    topology.candidates(U,W,D,Z['a'],M,'long45')
    meta=json.loads(Path('long45-trees.json').read_text())
    p=progressive.pack(D);p/=np.linalg.norm(p)
    for count,tree,penalty in [('45','relative',.0015),('48','two_only',0.)]:
        if count not in variants:continue
        U,W=fresh.loadvw('long'+count)
        E=np.array(meta['records'][tree]['edges'])
        progressive.schedule(U,W,M,p,E,'full'+count,'price',1.05 if count=='45' else 1.15,'full',penalty,6.6e-6)
        compare(['full'+count+'.npz'])
        gc.collect();t.cuda.empty_cache()
        polish.optimize('full'+count,'edit'+count,8,6.6e-6)
        compare(['edit'+count+'.npz'])
        gc.collect();t.cuda.empty_cache()
    print('GPU peak reserved',t.cuda.max_memory_reserved(),flush=True)
def finalize(variants):
    from refine import process
    if not Path('one.dll').exists():
        subprocess.run(['g++','-O3','-std=c++17','-ffast-math','-static','-shared','one.cc','-o','one.dll'],check=True)
    for v in variants:
        name='edit'+v
        row=process(name,price=.09)
        compare([name+'-measured.npz'])
        if row['lambda_eff']>46.95 or row['error_1']>.0199:
            process(name,price=.32,alias=name+'t')
            compare([name+'t-measured.npz'])
if __name__=='__main__':
    stages=sys.argv[1:] or ['inputs','train','finish']
    variants=[x for x in stages if x in ('45','48')] or ['45','48']
    if 'inputs' in stages:inputs()
    if 'train' in stages:train(variants)
    if 'finish' in stages:finalize(variants)
