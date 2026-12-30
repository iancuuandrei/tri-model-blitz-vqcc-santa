# SPDX-License-Identifier: Apache-2.0
"""Astra 98. Recover a legal grid with re-opened L12 groups and fixed assignment descent."""
from bank98 import *
from scale96 import promote
def run(arm,source,cycles,tag='steady'):
    checkenv()
    if source=='best':
        p=HERE/json.loads((HERE/'extensions'/(arm+'fit')/'best.json').read_text())['path']
    elif source.startswith('step'):
        p=HERE/'extensions'/(arm+'fit')/(source+'.npz')
    else:
        p=HERE/'arms'/arm/(source+'.npz')
    assert p.resolve().is_relative_to(HERE)
    previous=json.loads(p.with_suffix('.cpu.json').read_text())
    assert digest(p)==previous['sha256']
    cfg=json.loads((p.parent/'config.json').read_text())
    dest=arm+tag
    folder=HERE/'extensions'/dest;folder.mkdir(parents=True)
    raw=Raw();raw.dual()
    inp=load()
    q,w,o=loadq(p);raw.e=np.load(p)['tree_edges']
    spec=cfg['chains']
    derive(q,spec)
    cfg.update(origin98=p.relative_to(HERE).as_posix(),input98=digest(p),passes98=int(cycles))
    savejson(folder/'config.json',cfg)
    records={}
    def write(label):
        ans=save_result(raw,folder,label,q,w,o,records,inp)
        assert ans['sha256']==digest(folder/(label+'.npz'))
        return ans
    def errs():
        y=y_of(decode(q[76:],raw.e),w)
        H=raw.base-unpack(o.ravel()@y)
        return 1000*np.linalg.norm(matched(H,decode(q[:76],raw.e))[0]),1000*np.linalg.norm(y.T@y-raw.M)
    info('origin98',source,errs())
    for i in range(int(cycles)):
        e1,e2=errs()
        if i and e2>22.4 and e1<22:break
        wt=.095 if e1>23.0 else (.042 if e1>21.0 else (.016 if e1>19.65 else .003))
        refresh(raw,q,w,o,spec,wt*(.17 if i%2==0 else .60),margin=1.008)
        for j in range(10 if i==0 else (7 if i%2 else 8)):
            e1,e2=errs()
            a=.14 if e1>25 else .058 if e1>21.0 else .019 if e1>19.60 else .003 if e1>17.0 else .0003
            if j in (1,5,6):a*=.14
            n=step_joint(raw,q,w,o,spec,a,j)
            if not n:break
            if j==3:q,_=sweep(raw,spec,q,w,o,i)
        q,err=sweep(raw,spec,q,w,o,i)
        y=y_of(decode(q[76:],raw.e),w)
        w,o=gap_retract(raw,y,w,o)
        info('after',i,errs())
        if err<.0203 and errs()[1]<20.2 and write('grid'+str(i))['passes']:break
        cut=[.01969,.01976,.01981,.01984][min(i,3)]
        eta=[6.e-7,1.2e-7,4.e-8,3.e-7,7.e-8,1.e-8][i%6]
        w,o,st=continuation(raw,q,w,o,12. if i%2==0 else 17.,eta,cut,n=300)
        q,_=sweep(raw,spec,q,w,o,i)
        v=write('step'+str(i))
        if v['passes']:break
        info('refit',st)
        best=min(records.values(),key=select_key)
        if i and best['official']['error_2']>.02265:break
        if select_key(v)[1]>select_key(best)[1]+.28:
            q,w,o=loadq(HERE/best['path'])
        if i>=1 and max(best['official']['error_2'],best['official']['error_1'])<.020083:
            for j in range(2):
                q,w,o=loadq(HERE/best['path'])
                q,_=sweep(raw,spec,q,w,o,i)
                w,o,st=continuation(raw,q,w,o,15.+10*j,[1.1e-7,2.e-8][j],.01993,n=400)
                q,_=sweep(raw,spec,q,w,o,i)
                v=write('close'+str(i)+'_'+str(j))
                best=min(records.values(),key=select_key)
                if v['passes']:break
            if best['passes']:break
    best=min(records.values(),key=select_key)
    savejson(folder/'best.json',best)
    print(dest,best['passes'],best['official'],flush=True)
    if best['passes']:promote(HERE/best['path'],HERE/'arms'/dest)
if __name__=='__main__':run(*sys.argv[1:])
