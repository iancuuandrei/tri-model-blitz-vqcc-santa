# SPDX-License-Identifier: Apache-2.0
"""Feasibility test for a deeper eight-face fold. No circuit is claimed here."""
import numpy as np
from model import *
from training import apply_plan

def grid(u,cp,edges,q):
    faces=np.arange(4096).reshape(8,512)
    faces[7]=faces[7,::-1]
    lut=faces.T
    v=np.zeros((4096,76))
    v[76:3976]=u.reshape(-1,76)
    wt=np.zeros(4096)
    wt[76:3976]=cp.ravel()**2
    v=v[lut]
    wt=wt[lut]
    mod=(1<<np.array((max(q),*q[1:]),int))[None,:,None]
    r=np.arange(1<<max(q))[None,None]
    z=np.zeros((4096,75),dtype=np.int32)
    for t in range(74,-1,-1):
        p,c=edges[t]
        theta=np.arctan2(v[:,:,c],v[:,:,p])*(4096/(2*np.pi))
        amp=v[:,:,c]**2+v[:,:,p]**2
        codes=np.rint((theta[:,:,None]-r)/mod)*mod+r
        losses=(codes-theta[:,:,None])**2*(wt*amp)[:,:,None]
        j=losses.sum(1).argmin(1)
        final=codes[np.arange(512),:,j].astype(np.int32)
        z[lut,t]=final%2048
        v[:,:,p]=np.sqrt(amp)*np.where((final&2048)==0,1,-1)
    for k in range(1,8):
        valid=(lut[:,k]<3976)&(lut[:,0]>=76)
        assert not np.any((z[lut[valid,0]]^z[lut[valid,k]])&((1<<q[k])-1))
    return z[76:3976]

def main():
    data=get_data()
    u,w,o,e=(data[n] for n in ('u','w','o','edges'))
    _,cp=leverages(u,w)
    g=np.argsort(-np.linalg.norm(cp,axis=1))
    rows=np.argsort(-cp[g],axis=1)
    orig=apply_plan(u,g,rows)
    wt=apply_plan(w,g,rows)
    _,cp=leverages(orig,wt)
    out=[]
    for q in [(0,2,4,5,5,6,6,6),(0,3,4,4,5,6,6,6),(0,1,2,3,4,4,5,5)]:
        z=grid(orig,cp,e,q)
        uq=unit(decode(z,e,12)).reshape(orig.shape)
        x=factors(uq,wt)
        err=float(np.linalg.norm(residual(data,x)))
        r=2*(11*7-sum(q))
        row=dict(control_bits=3,J=2,bits=12,sync=q,correction_wires=r,
                 ladder_wires_remaining=128-12-24-r,error_2_before_refit=err)
        out.append(row)
        print(row,flush=True)
    Path("octet.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":
    main()
