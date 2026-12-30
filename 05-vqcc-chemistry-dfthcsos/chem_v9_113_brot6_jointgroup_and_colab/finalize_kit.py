# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
w=Path('colab_v9_sub200m')
def edit(name,a,b):
    f=w/(name+'.py')
    z=f.read_text()
    if a not in z:assert b in z;return
    f.write_text(z.replace(a,b),newline='\n')
edit('campaign113',"""    if n:args+=['--levels']+['2']*n""","""    if n:args+=['--levels']+['2']*n
    if n and os.getenv('TITAN_GRAPHS','1')=='1':args+=['--graphs']""")
edit('campaign113',"""                    LM(p,u,w,cg=12).test()""","""                    LM(p,u,w,cg=12).test()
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
                        assert float(trial.backward(v,aux).abs().max())<1.e-11""")
edit('fine4',"""        calls=lbfgs(model,iters,graphs)""","""        calls=lbfgs(model,iters,graphs)""")
edit('test113',"""            for k in (10,14):""","""            converted=q^(np.tile(np.arange(len(q))[:,None]%2,(1,75)).astype('u1')*64)
            for n in (4,8,10,12):
                validate(enforce(converted,weights,n),n)
            for k in (10,14):""")
edit('campaign113',"""        if d.is_file() and digest(f)==digest(d):continue""","""        if d.is_file() and digest(f)==digest(d):continue""")
edit('campaign113',"""    if not any(folder.iterdir()):
        mirror(backup,folder)""","""    if not any(folder.iterdir()):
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
            tmp.replace(local)""")
for p in w.rglob('*'):
    if p.suffix in ('.sh','.md','.py') and 'dfthcsos' not in p.parts:
        p.write_bytes(p.read_bytes().replace(b'\r\n',b'\n'))

