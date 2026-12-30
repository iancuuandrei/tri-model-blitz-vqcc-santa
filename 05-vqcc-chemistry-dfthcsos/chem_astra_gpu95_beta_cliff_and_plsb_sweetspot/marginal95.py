# SPDX-License-Identifier: Apache-2.0
"""Local selection statistic for a limited late-wave release experiment."""
from recovery95 import *
from weights94 import exact_refit
from itertools import combinations
def statistic(name):
    checkenv()
    folder=HERE/'runs'/name
    m=json.loads((folder/'report.json').read_text())
    z=dict(np.load(folder/'grid.npz'));q,e,w=z['q'],z['e'],z['w']
    x=Raw();u=decode(q,e)
    y=tensor(u,w);r,b,c=w.shape
    resid=(y@y.T)@y-y@x.M
    proj_grad=(4*(w@resid.reshape(r,c,-1))).reshape(-1,len(I))
    gu=np.empty_like(u)
    for i in range(0,len(u),96):
        sl=slice(i,i+96)
        gu[sl]=2*(unpack(proj_grad[sl])@u[sl,:,None])[:,:,0]
    del proj_grad
    a=np.zeros_like(u);a[:,0]=1.
    amp=np.empty_like(q,dtype=float);g=np.empty_like(amp)
    co=np.cos(step*q);si=np.sin(step*q)
    for k,(i,j) in enumerate(e):
        amp[:,k]=a[:,i];a[:,j]=si[:,k]*amp[:,k];a[:,i]*=co[:,k]
    for k in range(74,-1,-1):
        i,j=e[k]
        g[:,k]=step*amp[:,k]*(co[:,k]*gu[:,j]-si[:,k]*gu[:,i])
        gu[:,i]=co[:,k]*gu[:,i]+si[:,k]*gu[:,j]
    H=curvature(np.vstack([np.zeros((76,75),'u1'),q]),e,w,np.zeros(76))[76:]
    H=H.clip(1e-20)
    G=g.reshape(-1,15,5);H=H.reshape(-1,15,5)
    L=Lock(m['widths'],m['plant'],m['seed'],m['checks'])
    A=signed(q).reshape(-1,15,5)
    costs={}
    for width in set(m['widths'])|{0}:
        vals=[]
        for k in range(15):
            near=(A[:,k]-(G[:,k]/(2*H[:,k])).clip(-4,4)).clip(-32,31)
            if not width:
                d=np.rint(near)-A[:,k];gain=-(d*(G[:,k]+H[:,k]*d)).sum(1)
            else:
                bins=(A[:,k,None,:]&7)^kernel(L,width)[None]
                d=bins+8*np.rint((near[:,None,:]-bins)/8).clip(-4,3)-A[:,k,None,:]
                gain=-(d*(G[:,k,None,:]+H[:,k,None,:]*d)).sum(-1).min(-1)
            vals.append(float(np.maximum(0,gain).sum()*1e6))
        costs[width]=vals
    choices={}
    for depth in (8,9,10):
        top=[]
        for active in combinations(range(3,15),depth):
            widths=[8 if k in active else 0 for k in range(15)]
            gain=sum(costs[max(widths[k:k+2])][k] for k in range(15))
            top.append((gain,active))
        top.sort(reverse=True)
        choices[depth]=dict(best=top[:4],suffix=next(row for row in top if row[1]==tuple(range(15-depth,15))))
    for k,v in costs.items():print(k,np.round(v,3),flush=True)
    for k,x in choices.items():print(k,x['best'][0],x['suffix'])
    savejson(folder/'marginals.json',dict(gains_mHa_squared=costs,choices=choices,process=cpu_info(),note='Diagonal single-cell gains. No actual errors or achievable scores inferred.'))
if __name__=='__main__':statistic(sys.argv[1])
