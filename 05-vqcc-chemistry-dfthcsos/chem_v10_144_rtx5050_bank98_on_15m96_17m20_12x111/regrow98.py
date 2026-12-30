# Modified by Astra #144 for dynamic shapes and bounded RTX search.
# SPDX-License-Identifier: Apache-2.0
"""Astra 98 alternative on the lower-cost H1. Use weaker early one-body penalties."""
from bank98 import *
from weights94 import exact_refit
from scale96 import promote
def run(path,tag,cycles):
    checkenv()
    p=Path(path).resolve()
    assert p.is_relative_to(HERE)
    original=json.loads(p.with_suffix('.cpu.json').read_text())
    assert digest(p)==original['sha256']
    cfg=json.loads((p.parent/'config.json').read_text())
    folder=HERE/'extensions'/tag;folder.mkdir(parents=True,exist_ok=True)
    from engine144 import context
    raw,inp=context()

    q,w,o=loadq(p);raw.e=np.load(p)['tree_edges']
    spec=cfg['chains']
    derive(q,spec)
    cfg.update(origin_relax=p.relative_to(HERE).as_posix(),input_relax=digest(p),cycles98=cycles)
    savejson(folder/'config.json',cfg)
    records={}
    def write(label):
        return save_result(raw,folder,label,q,w,o,records,inp)
    def assess():
        if os.getenv("CPU_SEARCH144"):
            y=y_of(decode(q[76:],raw.e),w)
            one=1000*np.linalg.norm(matched(raw.base-unpack(o.ravel()@y),decode(q[:76],raw.e))[0])
            return one,1000*np.linalg.norm(y.T@y-raw.M)
        from fast144 import d,project,cpu
        u=decode(q[76:],raw.e);r,b,c=w.shape
        y=(d(w).transpose(1,2)@project(d(u)).reshape(r,b,-1)).reshape(r*c,-1)
        one=1000*np.linalg.norm(matched(raw.base-unpack(cpu(d(o.ravel())@y)),decode(q[:76],raw.e))[0])
        return one,1000*(y.T@y-raw.gM).norm().item()
    far=original["official"]["error_2"]>.0225
    for i in range(1 if far else 4):
        w=exact_refit(decode(q[76:],raw.e),w,raw.target,6)
        refresh(raw,q,w,o,spec,0.)
        info('relax',i,assess())
        q=two(raw,q,w,spec,4 if far else 10 if not i else 6)
    w=exact_refit(decode(q[76:],raw.e),w,raw.target,8)
    info('block',assess())
    write('relaxed')
    for i in range(cycles):
        if i:
            best=min(records.values(),key=select_key)
            if best['official']['error_2']>.02265 and i>=2:break
            q,w,o=loadq(HERE/best['path'])
        for j in range(6 if far else 12):
            e1,e2=assess()
            if e1<19.2 and j>=9:break
            a=(.09 if e1>35 else .028 if e1>23 else .013 if e1>20.3 else .004 if e1>19 else .0004)*[.6,1.3,.85,.45,1.1,.5][i%6]
            if j in (3,7):a*=.25
            if j==0 and i==0:refresh(raw,q,w,o,spec,a)
            n=step_joint(raw,q,w,o,spec,a,j)
            if not n:break
            if j%4==3:q,_=sweep(raw,spec,q,w,o,i)
        q,_=sweep(raw,spec,q,w,o,i)
        info('warm',i,assess())
        w,o=gap_retract(raw,y_of(decode(q[76:],raw.e),w),w,o)
        if max(assess())<20 and write('grid'+str(i))['passes']:break
        w,o,st=continuation(raw,q,w,o,14.,[4e-7,1e-7,3.e-8,6e-7,8.e-8,1.e-8][i%6],.01987,n=75 if far else 280)
        q,_=sweep(raw,spec,q,w,o,i)
        if write('step'+str(i))['passes']:break
    best=min(records.values(),key=select_key)
    savejson(folder/'best.json',best)
    print(tag,best['passes'],best['official'],flush=True)
    return best
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))

