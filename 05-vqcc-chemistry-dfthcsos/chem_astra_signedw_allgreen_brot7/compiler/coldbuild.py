# SPDX-License-Identifier: Apache-2.0
"""Compile the cold chart from scratch using the #28 general and paired solvers."""
from pathlib import Path
import numpy as np
import shutil,json,os,sys,subprocess,time
from archive import dump,package,sha
ROOT=Path(__file__).resolve().parent
def paired(k,src,where):
    folder=where/f'w{k}';folder.mkdir(parents=True)
    for name in ('cuts.so','libfinish.so','libpad.so','subalgebra.so','relation.exe'):
        shutil.copyfile(ROOT/name,folder/name)
    os.chdir(folder)
    os.environ['LOAD_NPZ']=str(src)
    from relation import run
    from finish import finish,build
    from pad import parity
    w=np.load(src,allow_pickle=False)['angle_words']
    assert int(w.max())<64
    for attempt in range(5):
        cover=run(k,w,16,21,14,532+83*attempt)
        if not cover:continue
        dump(f'paired{k}.json',cover)
        os.environ['USE_PAD']='0'
        if attempt < 2:
            try:
                parity(k)
                os.environ['USE_PAD']='1'
            except (RuntimeError,AssertionError,StopIteration):
                print(k,'no lift',flush=True)
        p=build(k,27,1000,1300,136+100*k+attempt)
        if not p:continue
        if os.environ['USE_PAD']=='1':
            desc=json.loads(p.read_text())
            desc[2]['phi']=json.loads(Path(f'pad{k}.json').read_text())[1]['phi']
            dump(p,desc)
        for count in range(3):
            try:finish(p,'stage',1,testps=(5,4),startseed=711+count)
            except (RuntimeError,AssertionError,ValueError) as e:
                print('reschedule',k,repr(e),flush=True)
                continue
            dst=Path('stage')/f'angle_k_{k}.plan'
            if dst.exists() and (count==2 or sum(x.startswith('s ') for x in dst.read_text().splitlines())<=247):
                shutil.copyfile(dst,where/dst.name)
                print('paired',k,attempt,flush=True)
                return
        if (Path('stage')/f'angle_k_{k}.plan').is_file():
            shutil.copyfile(Path('stage')/f'angle_k_{k}.plan',where/f'angle_k_{k}.plan')
            return
    raise RuntimeError(f'No paired cover for loader {k}')
def build_all(src,name,limit=15):
    src=Path(src).resolve()
    os.chdir(ROOT)
    data=np.load(src,allow_pickle=False)
    assert data['angle_words'].shape==(1219,75) and data['W'].shape==(9,127,45)
    p=ROOT/('plans_'+name)
    p.mkdir()
    d38=p/'b38';d38.mkdir()
    from generic import run as general
    from emit import compile_folder
    from checkmutations import run as mutations
    from planes import Dataset
    start=time.monotonic()
    profile=[Dataset(data['angle_words'],k).b for k in range(15)]
    print('quotient dimensions',profile,flush=True)
    general(src,p/'b47')
    for k in range(limit):
        with (p/f'paired{k}.txt').open('w') as log:
            result=subprocess.run([sys.executable,'-B','-u',__file__,'worker',str(k),str(src),str(d38)],stdout=log,stderr=subprocess.STDOUT)
        print(k,result.returncode,'seconds',round(time.monotonic()-start,1),flush=True)
    compile_folder(src,[p/'b47',d38],name)
    assert sha(Path(name)/'submission.npz')==sha(src)
    r=package(name)
    neg=mutations(name)
    assert neg['mutations_rejected']==240
    dump(name+'.negative.json',neg)
    dump(p/'summary.json',dict(input=sha(src),profile=profile,receipt=r,seconds=time.monotonic()-start))
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    if sys.argv[1]=='worker':paired(int(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]))
    else:build_all(sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 15)

