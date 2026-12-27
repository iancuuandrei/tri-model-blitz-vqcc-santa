# SPDX-License-Identifier: Apache-2.0
"""Sequential full-XOR loader pipeline in which every loader may use the dead
words of its own batch. 3|8 loaders: engine38 (--dead) then the window
rescheduler; coded 4|7 runs: the C-4 planner. Each loader is planned against the
table written by its predecessor, so all delta chains stay consistent."""
from reduced import *
import window as win
import subprocess, shutil, os, io, contextlib
HERE=Path(__file__).resolve().parent
E38_ENV=dict(VQ_E38_PEEL='1',VQ_E38_BUDGET='17',VQ_E38_ANCHORS='3',VQ_E38_EARLY='27')
def e38(k,w,dead,out,early='27',seeds=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    np.save(out/f'in_{k}.npy',np.ascontiguousarray(w,np.int64))
    np.save(out/'dead.npy',np.ascontiguousarray(dead,np.int64))
    env=dict(os.environ,**E38_ENV);env['VQ_E38_EARLY']=str(early)
    if seeds:env['VQ_E38_SEEDS']=str(seeds)
    d=out/f'e38_{k}_{early}'
    cmd=[str(HERE/'build38/plan'),str(out/f'in_{k}.npy'),str(d),'--no-wires','--qubits','127','--engine','38','--k',str(k),'--dead',str(out/'dead.npy')]
    r=subprocess.run(cmd,env=env,capture_output=True,text=True)
    if r.returncode:raise RuntimeError(r.stderr[-400:])
    j=json.loads(r.stdout)
    w2=np.load(d/'words_written.npy')
    return w2,d/f'angle_k_{k}.plan',j['by_loader'][0]
def window_best(k,plan,w,dest,seeds=(0,1,2)):
    win.TABLE=w
    best=None
    for s in seeds:
        for p in (5,6,7,8,10,12):
            tmp=Path(dest)/f'win_{k}.tmp'
            buf=io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    cost,det=win.build(k,plan,tmp,Random(235+k+1000*s),protect=p)
            except Exception as e:
                cost,det=None,repr(e)[:60]
            if cost and (best is None or cost<best[0]):
                best=(cost,det,s,p);shutil.copyfile(tmp,Path(dest)/f'angle_k_{k}.plan')
    win.TABLE=None
    return best
def c4run(ks,w,dead,dest,seed,optimize=False):
    if optimize:os.environ['C4_OPTIMIZE']='1'
    else:os.environ.pop('C4_OPTIMIZE',None)
    rows=[]
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):
        for k in ks:rows.append(build_reduced(k,None,dest,seed,w,dead))
    os.environ.pop('C4_OPTIMIZE',None)
    return rows
def main(dest,early='27',seeds38=''):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    pack=dict(np.load('guarded.npz'))
    w=pack['angle_words'].copy();orig=w.copy()
    dead=deadmask(orig,pack['tree_edges'])
    log=[];t0=time.time()
    def note(k,eng,ccx,extra=None):
        log.append(dict(k=k,engine=eng,ccx=ccx,extra=extra))
        print(k,eng,ccx,extra,round(time.time()-t0,1),flush=True)
        (dest/'report.json').write_text(json.dumps(log,indent=2)+'\n')
    order=[('38',[0]),('38',[1]),('c4',[2,3,4],616,False),('38',[5]),('c4',[6],616,False),
           ('38',[7]),('c4',[8,9,10],753,True),('38',[11]),('c4',[12,13,14],713,False)]
    for item in order:
        if item[0]=='38':
            k=item[1][0]
            w2,plan,info=e38(k,w,dead,dest/'e38',early,seeds38 or None)
            assert not np.any((w2!=w)&~dead)
            w=w2
            b=window_best(k,plan,w,dest)
            note(k,'3|8',b[0] if b else None,dict(e38=info['toffoli'],window=b[1] if b else None,seed=b[2] if b else None,protect=b[3] if b else None))
        else:
            _,ks,seed,opt=item
            rows=c4run(ks,w,dead,dest,seed,opt)
            for r in rows:note(r['k'],'4|7 C-4',r['ccx'],[g['products'] for g in r['groups']])
        assert not np.any((orig!=w)&~dead)
        pack['angle_words']=w;np.savez(dest/'factor.npz',**pack)
    print('TOTAL',sum(x['ccx'] for x in log),'changed dead words',int((orig!=w).sum()),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
