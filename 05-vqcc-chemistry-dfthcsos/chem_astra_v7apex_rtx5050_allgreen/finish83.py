# SPDX-License-Identifier: Apache-2.0
"""One-body recovery without changing any protected delta, then joint W, gap and offset fit."""
from coupled import *
from orientation import pure
from structured import check_quad,check_six
from grouped import prices1
from codes import signed
from physics import matched
def optimize_one(x,H,tree,off,upto,head=0):
    # Move only the free portion of the one-body rows. Reassign eigenvalues on each trial.
    rows=decode(x^off,tree)
    e=matched(H,rows)[0];best=np.vdot(e,e)
    for it in range(12):
        g,h=prices1(x^off,H,tree)
        de=np.rint(-g/np.maximum(h*2.005,1.e-23)).clip(-2,2)
        de[:,:head]=0;de[:,upto:]=0
        v=signed(x)
        delta=(v+de).clip(-32,31)-v
        gains=-delta*(g+delta*h)
        col=gains.argmax(1);i=np.arange(76);sel=gains[i,col]>1.e-18
        y=x.copy();y[i,col]=((v+delta)[i,col]%128).astype('u1')
        alt=decode(y^off,tree)
        num=0
        for j in i[sel]:
            old=rows[j].copy();rows[j]=alt[j]
            er=matched(H,rows)[0];m=np.vdot(er,er)
            if m+1.e-14<best:x[j]=y[j];best=m;num+=1
            else:rows[j]=old
        if not num:break
    return rows
def finish(raw,name,source,label,steps=220):
    x,w,o,tree,meta=read_grid(name,source)
    log=LogCPU(HERE/'runs'/name/label)
    L,m,nf=meta['L'],meta['m'],meta['nf']
    off=planted_shift(len(x));pure(x^off)
    if L==6:check_six(x,meta['six'],m)
    elif L==12:check_quad(x,m,nf)
    else:chain.check(x,meta['plans'])
    head=5*(14-nf) if L!=15 else 5*meta['chains'][0]['start']
    u=decode((x^off)[76:],tree)
    y=y_of(u,w)
    o0,_=raw.offsets(y,w,steps=2200)
    # Choose the best exact no-word-change initialization under the actual one-body loss.
    candidates=[]
    for p in (o,*[soften(raw,y,o0,k) for k in (.04,.105,.15,.235)]):
        wh,oh=gap_retract(raw,y,w,p)
        yh=y_of(u,wh)
        H=raw.base-unpack(oh.ravel()@yh)
        e1=1000*np.linalg.norm(matched(H,decode((x^off)[:76],tree))[0])
        e2=1000*np.linalg.norm(yh.T@yh-raw.M)
        candidates.append((e2+max(e1-18.,0.),wh,oh,H))
    _,wh,oh,H=min(candidates,key=lambda v:v[0])
    rows=optimize_one(x[:76],H,tree,off[:76],head,20 if L==6 else 0)
    y=y_of(u,wh)
    if np.linalg.norm(matched(H,rows)[0])>.01938:
        oh=absorb_one(raw,y,wh,oh,rows,cut=.01938)
    oh=active_offsets(raw,y,wh,oh,rows,cut=.01955)
    wf,of=gap_retract(raw,y,wh,oh)
    wf,of=rotate(wf,of,iters=180)
    q=canonical(x,tree,off)
    with Checks(log) as reader:
        eng=SimpleNamespace(raw=raw,tie=layout(*w.shape[:2]),edges=tree,log=log,checks=reader,keep_words=True)
        rec=reader.trial(eng,'rows',q[76:],wf,q[:76],of)
        z=read_candidate(eng,rec)
        recs=[rec]
        schedule=[(1.2,.01950,2.1e-6,7.e-6,steps),(7.5,.01968,1.8e-6,3.e-6,steps)]
        if rec['official']['error_2']>.023 and L!=6:schedule=schedule[:1]
        if rec['official']['error_2']<.021:schedule.append((11.,.01978,1.5e-6,2.e-6,steps))
        recs+=Coupled(raw,z).optimize(eng,'joint',schedule)
        best=min(recs,key=priority)
        fn=release(eng,name,meta,best) if best['gate'] else None
        savejson(log.path/'plans.json',meta)
        savejson(log.path/'report.json',dict(best=best,source=source,archive=fn,followers=nf,L=L,m=m))
        log('done',published=fn,metrics=best['official'])
if __name__=='__main__':
    raw=Raw();raw.dual();failed=False
    for spec in sys.argv[2:]:
        source,label,n=spec.split('/')
        try:
            finish(raw,sys.argv[1],source,label,int(n))
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print('recorded exception',source,label,repr(exc),flush=True)
            failed=True
    assert 'torch' not in sys.modules and not failed

