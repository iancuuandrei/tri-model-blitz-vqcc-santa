# SPDX-License-Identifier: Apache-2.0
"""Search for in-flight low numerator parities using compulsory decisions of a rational minimax fit."""
from u0lp import *
from time_span import pack
def nominal(w,t,kk,ids=None,drop=0):
    if ids is None:ids=slice(None)
    a=t['W'+str(kk)][ids]
    u=a>>drop
    e=((u<<(28+drop))+(w['oct'][ids].astype(U)<<61)-refs()[ids,0]).view(I)
    return u,e
def delta0(drop=0):
    r=json.loads((BASE/'receipts/phase_stream_candidates.json').read_text())['full_checks']['y0^k0^k1']
    p=r['mods'][:];p[0]-=1<<28
    return np.array(p[drop:],I)
def domains(w,t,d,drop=0):
    z=np.empty((2,N),I)
    for x in chunks(65536):
        ids=slice(int(x[0]-1),int(x[-1]))
        for side in range(2):
            col,ee=nominal(w,t,side,ids,drop)
            z[side,ids]=refs()[ids,1].view(I)-np.abs(ee+subset_sum(col,d))
    return z
def full_response(w,t,decisions,starter,drop=0):
    W=np.where(decisions,t['W1'],t['W0'])>>drop
    e=((W<<(28+drop))+(w['oct'].astype(U)<<61)-refs()[:,0]).view(I)
    return full_fit(W,e,refs()[:,1].view(I),33-drop,starter)
def ideal(drop=0):
    w=get();t=tables();data=[];d=delta0(drop)
    for i in range(4):
        z=domains(w,t,d,drop)
        ref=z.max(axis=0)
        choice=z[0]<z[1]
        print('ideal',i,'min',int(ref.min()),'worst',int(ref.argmin()+1),flush=True)
        starter=np.r_[np.arange(255),worst_rows(ref,240)]
        del z,ref
        task=full_response(w,t,choice,starter,drop)
        d=np.array(task['mods'],I)
        print('fit',task['min_margin'],'duplicate',data and data[-1]['mods']==task['mods'],flush=True)
        same=bool(data and data[-1]['mods']==task['mods'])
        data.append(task)
        if same:break
    z=domains(w,t,d,drop)
    samples={}
    for m in (-20,0,10,20,30,40,45,50,55,60,62,64,66,68,70,75,80,85,90,95):
        y=z<m*1000000
        unique=y[0]^y[1];one=np.flatnonzero(unique)
        nbad=int((y[0]&y[1]).sum())
        if len(one)>5500 or nbad>40:continue
        samples[m]=dict(forced=int(len(one)),ones=int(y[0,one].sum()),bad=nbad)
        print(m,samples[m],flush=True)
    write(f'uideal{drop}',dict(drop=drop,iterations=data,margins=samples))
if __name__=='__main__':
    for a in sys.argv[1:]:ideal(int(a))
