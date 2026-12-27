# SPDX-License-Identifier: Apache-2.0
"""Build a diagnostic experiment from an empty directory on the original Windows stack."""
from pathlib import Path
import os,subprocess,sys,hashlib,time,json
src=Path(__file__).resolve().parent
base=src.parent
work=base/'work'
logs=base/'logs'
work.mkdir(exist_ok=True)
logs.mkdir(exist_ok=True)
os.environ.update(TEMP=str(work),TMP=str(work),CUDA_CACHE_PATH=str(work),TORCHINDUCTOR_CACHE_DIR=str(work/'inductor'),
                  PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(src),CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUTF8='1',
                  OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
os.environ.setdefault('DFTHCSOS',r'D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos')
def run(name,opts='',log=None,**env):
    args=[sys.executable,'-B','-u',str(src/(name+'.py')),*opts.split()]
    print(time.asctime(),name,opts,flush=True)
    with open(logs/((log or name)+'.log'),'wb') as f:
        subprocess.run(args,cwd=work,env={**os.environ,**env},stdout=f,stderr=subprocess.STDOUT,check=True)
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def compare():
    expected=json.loads((src/'expected.json').read_text())
    actual={p:digest(work/p) if (work/p).exists() else None for p in expected}
    diff=[p for p in expected if actual[p]!=expected[p]]
    out=dict(checked=len(expected),mismatches=diff,sha256=actual)
    (work/'rebuild.json').write_text(json.dumps(out,indent=2))
    print('Compared',len(expected),'mismatches',diff,flush=True)
    if diff:raise RuntimeError('Reproduction failed')
def stage(op):
    if op=='inputs':
        if list(work.glob('*.npz')) or list(work.glob('*.npy')):raise RuntimeError('Start from a fresh extraction')
        run('verify_inputs','before','before')
        run('raw')
        run('density')
        subprocess.run(['g++','-O3','-std=c++17','-ffast-math','-static','-shared','-Wl,--export-all-symbols',str(src/'one.cc'),'-o','one.dll'],cwd=work,check=True)
    elif op=='base':run('start')
    elif op=='wide':
        run('wide')
        run('continuation','wide2:b1:sin:hub:82:154:9:1.2e-6:8e-10:1:40','B')
        run('measure','b1','checkB')
    elif op=='local':run('local')
    elif op=='direct':
        run('continuation','loc2:long1:sin:hub:107:225:10:6e-7:1e-9:1:36','long1')
        run('finalists','long1 pick 7','pick')
        run('measure','pick48 pick47 pick46 pick45','pickjoint')
    elif op=='cycles':run('cycles','pick48 cyc .12:39:138 .055:37:141 .024:32:154')
    elif op=='deep':run('deep')
    elif op=='research':
        run('common','wide bridge','trees')
        run('continuation','base:a1:admm:hub:35:90:0:2e-6:1e-9:1 base:s1:sin:hub:57:130:6:2e-6:1e-9:1 base:a2:warm:hub:60:117:9:2e-6:1e-9:.85','A')
        run('moves','s1:sc:8:5e-7:4','C',SIMPLE='1')
        run('measure','sc a1 a2','checkA')
        run('prunepath','litmus:b1 path:b1','prune',SIMPLE='1')
        run('moves','perturb:recover2:10:8e-7:4','litmus2')
        run('prunepath','path:b1','prune2',PREFIX='p',SWEEPS='8')
        run('thermal','perturb:litwarm:39:108:.92:1.2e-6:9:960 p170:reheat170:48:132:.87:1.2e-6:8:1600','reheat')
        run('reduce')
        run('structure','loc2 tree2 713 13000','tree2')
        run('adaptive','loc2:tree2:d1:sin:62:141:.50:5e-7:.38:9 loc2:tree2:d2:warm:65:140:.18:4e-7:.52:10','adapt')
        run('measure','long1 reheat170 litwarm p127','checkL')
        run('measure','d1 reheat127 s1','checkD')
        run('measure','d2','checkD2')
        run('readback','first-metrics b1-joint sc-joint a1-joint a2-joint base wide2','first-metrics')
        run('readback','more-metrics s1-joint d1-joint d2-joint long1-joint p127-joint litwarm-joint reheat170-joint reheat127-joint','more-metrics')
        run('blockfloor','long1-joint','floor1')
    elif op=='read':
        run('readback','final-metrics pick48-joint pick47-joint pick46-joint pick45-joint','final-metrics')
        run('verify_inputs','after','after')
        if (work/'before.json').read_bytes()!=(work/'after.json').read_bytes():raise RuntimeError('Input change')
    elif op=='check':compare()
    else:raise ValueError(op)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python with assertions on')
    for op in sys.argv[1:] or ['inputs','base','local','direct','read','check']:stage(op)
