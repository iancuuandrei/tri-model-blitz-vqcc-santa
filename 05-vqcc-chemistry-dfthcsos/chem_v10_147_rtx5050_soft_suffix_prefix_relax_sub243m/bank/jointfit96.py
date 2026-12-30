# Modified by Astra #144 for dynamic shapes and bounded RTX search.
# SPDX-License-Identifier: Apache-2.0
"""Combine legal row changes with gap-retracted coefficient refits. Keep the two-body objective active."""
from joint96 import *
from scale96 import promote
def run(path,tag,cycles):
    checkenv()
    p=Path(path).resolve()
    assert p.is_relative_to(HERE)
    cfg=json.loads((p.parent/'config.json').read_text())
    folder=HERE/'extensions'/tag
    folder.mkdir(parents=True,exist_ok=True)
    from engine144 import context
    raw,inp=context()

    q,w,o=loadq(p);raw.e=np.load(p)['tree_edges']
    spec=cfg['chains']
    derive(q,spec)
    cfg.update(joint_origin=str(p.relative_to(HERE)),parent_candidate=digest(p),cycles=cycles)
    savejson(folder/'config.json',cfg)
    records={};offs=[]
    def record(label):
        r=save_result(raw,folder,label,q,w,o,records,inp)
        offs.append((label,select_key(r)))
        return r
    for i in range(cycles):
        # Angular curvature contains the current contribution of each row to H1.
        # Taper the weight once the one-body error has slack.
        a=matched(raw.base-unpack(o.ravel()@y_of(decode(q[76:],raw.e),w)),decode(q[:76],raw.e))[0]
        e1=1000*np.linalg.norm(a)
        for j in range((9,9,10,12,12,14)[i]):
            if e1>21.5:alpha=.11
            elif e1>19.65:alpha=.045
            elif e1>18.3:alpha=.016
            elif e1>16.5:alpha=.004
            else:alpha=.0007
            if (i%2 and j<3) or j in (5,8):alpha*=.28
            hits=step_joint(raw,q,w,o,spec,alpha,j)
            if not hits:break
            if j%3==2:
                q,err=sweep(raw,spec,q,w,o,i);e1=1000*err
        q,err=sweep(raw,spec,q,w,o,i)
        y=y_of(decode(q[76:],raw.e),w)
        w,o=gap_retract(raw,y,w,o)
        info('after',i,err*1000,np.linalg.norm(y.T@y-raw.M)*1000)
        if err<.020 and np.linalg.norm(y.T@y-raw.M)<.0202 and record('grid'+str(i))['passes']:break
        w,o,st=continuation(raw,q,w,o,10.,[1.2e-6,5e-7,1.5e-7,8e-7,2e-7,6e-8][i],.01975,n=235)
        q,err=sweep(raw,spec,q,w,o,i)
        rr=record('step'+str(i))
        if rr['passes']:break
        info('coupling',st)
        best=min(records.values(),key=select_key)
        if i>0 and (select_key(best)[1]>2.0 or rr['official']['error_2']>.0225):break
        if i>0 and select_key(rr)[1]>select_key(best)[1]+.3:q,w,o=loadq(HERE/best['path'])
    best=min(records.values(),key=select_key)
    savejson(folder/'best.json',best)
    print(tag,best['passes'],best['official'],flush=True)
    return best
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))

