# SPDX-License-Identifier: Apache-2.0
from repair142 import *
def prior(src):
    if src.stem.endswith('_prep'):return {}
    return {int(k):tuple(v) for k,v in json.loads(Path('receipts/'+src.stem+'.wave.json').read_text())['layout'].items()}
def one(p,name,src,j,m,L,seed=4100,relax=False,iters=320):
    file=Path('receipts/'+name+'.wave.json')
    if file.exists():
        rec=json.loads(file.read_text())
        assert rec['source_sha']==sha(src)
        return Path('exports/'+name+'.npz'),rec
    layout=prior(src)
    spec=('trellis' if L==15 else 'coset',m,L)
    if relax:
        info=dict(src=src.stem,mode='relax')
        q=load(src)[0]
    else:
        pre='runs/'+src.stem.replace('_prep','')+'_b14_'+str(m)+'_'+str(L)
        if j==14 and seed==4100 and not layout and Path(pre+'.npy').exists():
            q=np.load(pre+'.npy')
            info=json.loads(Path(pre+'.json').read_text())
        else:
            q,info=scan(p,src,layout,j,[spec],seed)[0]
        layout={**layout,j:spec}
    return repair(p,src,layout,q,name,info,relax=relax,cycles=2,iters=iters)
def run(p):
    if "pilot" in sys.argv:
        src=Path("exports/11_127_35_prep.npz")
        for L in (13,14,12):
            name=f"t11_b14_m16_L{L}"
            file=f"runs/11_127_35_b14_16_{L}"
            q=np.load(file+".npy")
            info=json.loads(Path(file+".json").read_text())
            repair(p,src,{14:("coset",16,L)},q,name,info,cycles=3,iters=320)
        return
    from fast142 import activate
    activate()
    for track in (11,12):
        src=Path('exports/'+('11_127_35' if track==11 else '12_111_35')+'_prep.npz')
        for m,L in [(16,13),(16,14),(16,12),(16,15),(20,15)]:
            if Path('halt').exists():return
            name=f't{track}_b14_m{m}_L{L}'
            out,row=one(p,name,src,14,m,L,iters=130)
            if not row["best"]["passed"] and 20<row["best"]["metrics"]["e2_mHa"]<=22 and clock()-start<1650:
                one(p,name+"_prefix",out,14,m,L,relax=True,iters=110)
    for num in range(1,16):
        job=Path(f'stage{num}.py')
        until=clock()+105
        while not job.exists() and not Path('halt').exists() and clock()<until:time.sleep(1)
        if Path('halt').exists() or not job.exists():return
        if clock()-start>=2860:return
        log('stage_start',number=num,sha256=sha(job),elapsed=clock()-start)
        __import__(job.stem).run_stage(p,one,prior)
        log('stage_done',number=num,elapsed=clock()-start)




