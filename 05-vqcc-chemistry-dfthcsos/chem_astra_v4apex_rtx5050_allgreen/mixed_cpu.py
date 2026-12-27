# SPDX-License-Identifier: Apache-2.0
"""CPU-only independent pricing and constrained edits for J=5 grids."""
from readback import np, dm, HERE, load, digest
from column_prune import STEP,N,assign,plan,edit,parity,address
import json
import states
from types import SimpleNamespace
I,J=np.tril_indices(N)
D=len(I)
SC=np.sqrt(1.+(I!=J))
def matrix(inputs):
    v,fixed=inputs
    s=dm.symmetric_from_lower(fixed["Hsym_lower"],N).astype(float)
    m=v["tei"][I,J][:,I,J]*SC[:,None]*SC
    a=np.outer(s[I,J]*SC,(I==J).astype(float))
    m+=.5*(a+a.T)
    return m
def unpack(a):
    x=np.empty(a.shape[:-1]+(N,N))
    x[...,I,J]=x[...,J,I]=a/SC
    return x
def proj(u):
    return u[:,I]*u[:,J]*SC
def decode(q,tree):
    u=dm.reconstruct_u_vectors(q.astype(float)/64,tree)
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    return u
def data(q,w,tree,mat):
    u=decode(q,tree)
    y=(w.transpose(0,2,1)@proj(u).reshape(*w.shape[:2],D)).reshape(-1,D)
    res=y.T@y-mat
    return u,y,res,float(1000*np.linalg.norm(res))

def gradient(q,w,tree,u,y,res):
    gr=(w@(y@res).reshape(len(w),-1,D)).reshape(-1,D)
    gu=2*(unpack(gr)@u[:,:,None])[:,:,0]
    a=(w@y.reshape(len(w),-1,D)).reshape(-1,D)
    mu=np.einsum("ij,ij->i",a,a)
    c=np.cos(q*STEP); s=np.sin(q*STEP)
    v=np.zeros_like(u); v[:,0]=1.
    amp=np.empty_like(q,dtype=float)
    for k,(i,j) in enumerate(tree):
        amp[:,k]=v[:,i]
        v[:,i]=amp[:,k]*c[:,k];v[:,j]=amp[:,k]*s[:,k]
    g=np.zeros_like(amp)
    for k in reversed(range(len(tree))):
        i,j=tree[k]
        g[:,k]=amp[:,k]*(c[:,k]*gu[:,j]-s[:,k]*gu[:,i])
        gu[:,i]=c[:,k]*gu[:,i]+s[:,k]*gu[:,j]
    return g,mu[:,None]*amp**2

def prepare(k):
    folder=HERE/"runs/B28/mixed"/f"probe_J5_{k}"
    p=json.loads((folder/"map.json").read_text())
    assert digest(folder/"state.json")==p["state_sha256"]
    s=states.read(folder); q=s["q"]; w=s["w"]
    parts=[dict(k=t["k"],j=t["j"],P=np.array(t["P"],np.uint8)) for t in p["maps"]]
    return q,w,s["edges"],parts,[np.asarray(m) for m in p["masks"]],s["source_indices"]

def proposal(q,w,g,h,parts,masks,scale=1.05,permute=False):
    cur=[]
    for p in parts:
        j=p["j"]; sl=slice(5*j,5*j+5)
        v=plan(q[:,sl],g[:,sl],scale*h[:,sl],p["k"],p["P"],allow_gain=True)
        v["j"]=j; cur.append(v)
    raw=q.copy()
    for j in set(range(15))-{p["j"] for p in parts}:
        sl=slice(5*j,5*j+5)
        x=(q[:,sl].astype(int)+64)%128-64
        d=np.rint(-g[:,sl]/(2*scale*STEP*np.maximum(h[:,sl],1.e-23))).clip(-2,2).astype(int)
        raw[:,sl]=((x+d).clip(-32,31)%128).astype("u1")
    _,take,tags=assign(cur,masks,N,w.shape[1])
    if not permute: take=np.arange(len(q))
    new=edit(raw,cur,take,tags,5)
    delta=(new.astype(int)-q[take].astype(int)+64)%128-64
    gain=-(g[take]*delta/STEP+h[take]*delta**2).reshape(len(q),15,5).sum(-1)
    return new,take,gain

if __name__=="__main__":
    mat=matrix(load())
    for k in (14,15,16):
        q,w,tree,parts,masks,indices=prepare(k)
        u,y,res,e=data(q,w,tree,mat)
        g,h=gradient(q,w,tree,u,y,res)
        for do in (False,True):
            a,take,gain=proposal(q,w,g,h,parts,masks,1.025,do)
            wf=w.reshape(len(q),-1)[take].reshape(w.shape)
            q0=q[take]
            print(k,"before",e,"permute",do,"edits",np.sum(q0!=a),"predicted",np.sqrt(e**2-4e6*STEP**2*gain.sum()),"actual",data(a,wf,tree,mat)[3])
            if not do:
                for n in (10,50,100,250,500):
                    ids=np.argsort(-gain.ravel())[:n]
                    z=q0.copy()
                    z.reshape(-1,5)[ids]=a.reshape(-1,5)[ids]
                    print(n,data(z,wf,tree,mat)[3])

