# SPDX-License-Identifier: Apache-2.0
"""Sequential, resumable V9 campaign. Use from the supplied notebook or Linux."""
import os,sys,argparse,json,shutil,threading,hashlib,time,contextlib
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parent
def digest(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def mirror(source,dest):
    """Atomic per-file snapshots. Never delete or run anything from the backup."""
    for f in sorted(source.rglob('*')):
        if f.is_symlink() or f.suffix not in {'.npz','.npy','.json','.jsonl'} or '.partial.' in f.name:continue
        rel=f.relative_to(source)
        d=dest/rel
        if not d.resolve().is_relative_to(dest.resolve()):raise ValueError(rel)
        if d.is_file() and digest(f)==digest(d):continue
        d.parent.mkdir(parents=True,exist_ok=True)
        tmp=d.with_suffix(d.suffix+'.syncing')
        for _ in range(3):
            shutil.copyfile(f,tmp)
            if digest(f)==digest(tmp):
                tmp.replace(d)
                break
        else:raise IOError('unstable snapshot '+str(rel))
@contextlib.contextmanager
def sync(folder,backup):
    folder.mkdir(parents=True,exist_ok=True)
    if backup is None:
        yield
        return
    backup.mkdir(parents=True,exist_ok=True)
    if not any(folder.iterdir()):
        mirror(backup,folder)
    else:
        # Keep the newer local trajectory. Fill any interrupted restore gaps.
        for f in backup.rglob('*'):
            rel=f.relative_to(backup)
            if f.suffix not in {'.npz','.npy','.json','.jsonl'} or f.is_symlink():continue
            local=folder/rel
            if local.is_file():continue
            if not local.resolve().is_relative_to(folder.resolve()):raise ValueError(rel)
            local.parent.mkdir(exist_ok=True,parents=True)
            tmp=local.with_suffix(local.suffix+'.syncing')
            shutil.copyfile(f,tmp)
            if digest(f)!=digest(tmp):raise IOError(rel)
            tmp.replace(local)
    event=threading.Event()
    def worker():
        while not event.wait(600):
            try:
                mirror(folder,backup)
                print('Drive snapshot complete',time.ctime(),flush=True)
            except Exception as exc:print('Drive snapshot failed. Retrying in ten minutes.',repr(exc),flush=True)
    runner=threading.Thread(target=worker,daemon=True)
    runner.start()
    try:yield
    finally:
        event.set();runner.join()
        mirror(folder,backup)
        print('Final snapshot verified',backup,flush=True)
def jobs(preset,seeds):
    for i,seed in enumerate(seeds):
        if preset=='A':yield '24_63_24','both',4,seed,None
        if preset=='B':
            depth=(8,10,12)[i%3]
            yield '15_95_29','both',depth,seed,ROOT/'checks/15_95_29_margin.npz'
            yield '15_95_29','both',depth,seed,None
        if preset=='C':
            for n in ('26_63_20','16_95_26','24_63_20'):yield n,'continuous',0,seed,None
def config(folder,job,quick=False):
    from turbo import parse
    name,mode,n,seed,path=job
    args=['--out',str(folder),'--shapes',name,'--seeds',str(seed),'--bits','7','--mode',mode,
          '--deep','2' if quick else '360','--deep-cg','12' if quick else '96',
          '--stages','2' if quick else '240','--iters','2' if quick else '4000',
          '--lm-steps','1' if quick else '2','--cg','8' if quick else '32','--rounds','2' if quick else '195']
    if path:args+=['--input',str(path),'--edges',str(path)]
    if n:args+=['--levels']+['2']*n
    if n and os.getenv('TITAN_GRAPHS','1')=='1':args+=['--graphs']
    return parse(args)
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('preset',choices=list('ABC'))
    cli.add_argument('--seeds',type=int,nargs='+')
    cli.add_argument('--backup',type=Path)
    cli.add_argument('--quick',action='store_true',help='short CUDA integration run only')
    cli.add_argument('--strict-fp32',action='store_true')
    a=cli.parse_args()
    folder=ROOT/'runs'/(a.preset+('_quick' if a.quick else ''))
    backup=a.backup/folder.name if a.backup else None
    os.environ['TITAN_OUTPUT']=str(folder)
    os.environ['TITAN_TF32']='0'
    import torch
    from lm_engine import Problem,start,finish,flush
    from turbo import execute
    from raw_check import run
    from relax98 import relax
    seeds=a.seeds or ([113,114,115] if a.preset=='B' else [113,114])
    with sync(folder,backup):
        start()
        try:
            p=Problem()
            todo=list(jobs(a.preset,seeds))
            if a.quick:todo=todo[:1]
            for i,job in enumerate(todo):
                name,mode,n,seed,path=job
                cfg=config(folder,job,a.quick)
                if i==0:
                    from lm_engine import LM
                    from turbo import load_seed
                    u,w,_=load_seed(path or ROOT/'checkpoints'/(name+'.npz'),p.chem)
                    LM(p,u,w,cg=12).test()
                    if mode=='both':
                        from v9_lock import Chart
                        from lm_engine import gpu,cpu
                        from common import np,dm
                        with np.load(ROOT/'checks/15_95_29_margin.npz') as z:
                            words=z['angle_words'][:12].astype(float)
                            e=z['tree_edges']
                        trial=Chart(e)
                        v,aux=trial.forward(gpu(words*(np.pi/64)))
                        assert np.max(abs(cpu(v)-dm.reconstruct_u_vectors(words/64,e)))<1.e-11
                        assert float(trial.backward(v,aux).abs().max())<1.e-11
                    os.environ['TITAN_TF32']='0' if a.strict_fp32 else '1'
                    torch.backends.cuda.matmul.allow_tf32=not a.strict_fp32
                print('Starting',job,flush=True)
                dest=execute(p,cfg,name,seed,False)
                if mode=='both':
                    candidate=dest/'candidate.npz'
                    sub=dest/('follow'+str(n))
                    note=sub/'follower.json'
                    chosen=None
                    if note.exists():
                        old=json.loads(note.read_text())
                        trial=sub/old['best']['path']
                        if old['source']==digest(candidate) and trial.exists() and digest(trial)==old['best']['sha256']:chosen=trial
                    if chosen is None:chosen=relax(p,candidate,sub,n,cycles=1 if a.quick else 3)
                    run([candidate,chosen])
                flush()
                if backup:mirror(folder,backup)
        finally:finish()
if __name__=='__main__':main()
