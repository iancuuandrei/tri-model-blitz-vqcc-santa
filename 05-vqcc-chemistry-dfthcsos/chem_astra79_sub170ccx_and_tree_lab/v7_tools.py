"""Small integration surface for the V7 training loop. NumPy only, no global settings."""
from pathlib import Path
import numpy as np
HOME=Path(__file__).resolve().parent
def tree(kind='max_followers',shape='R11B'):
    if kind not in ('max_followers','min_q') or shape not in ('R11B','B28','R11','R14'):raise ValueError((kind,shape))
    t=np.load(HOME/('tree_'+kind+'.npy' if shape=='R11B' else 'trees/'+shape+'_tree_'+kind+'.npy'),allow_pickle=False)
    s=sign_certificate(t)
    if kind=='max_followers' and not s.all():raise ValueError('lost sign certificate')
    return t.copy()
def sign_certificate(edges,J=5):
    """For a canonical signed chart, report which edges are safe for every planted G."""
    seen={0}
    if edges.shape!=(75,2) or not np.issubdtype(edges.dtype,np.integer):raise ValueError('integer (75,2) expected')
    for p,c in edges:
        if p not in seen or c in seen or not 0<=c<76:raise ValueError('invalid root/edge order')
        seen.add(c)
    s=[0]*76;safe=np.zeros(75,bool)
    for k in range(74,-1,-1):
        p,c=edges[k]
        safe[k]=(s[p]>=0 and s[p]==s[c])
        s[p]=(s[p]^(1<<(k%J))) if safe[k] else -1
    return safe
def sign_rewrite(q,edges,g):
    """g[a,j] is a user-selected sign label for each address and lane."""
    q=np.asarray(q,np.int64).copy();g=np.asarray(g,np.int64)
    if not (q.shape==(len(g),75) and np.all(q>=0) and np.all(q<=127) and np.all((g==0)|(g==1))):raise ValueError('chart or labels')
    s=np.zeros((len(q),76),np.int64)
    for k in range(74,-1,-1):
        p,c=edges[k]
        t=q[:,k]*(1-2*(s[:,p]^s[:,c]))%128
        flip=(t>>6)^((t>>5)&1)^g[:,k%g.shape[1]]
        q[:,k]=t^(flip<<6)
        s[:,p]^=flip
    return q.astype('u1'),1-2*s[:,0]
def _rank(a):
    rows=np.packbits(np.ascontiguousarray(a,'u1'),axis=1,bitorder='little')
    b={}
    for v in rows:
        t=int.from_bytes(v.tobytes(),'little')
        while t:
            i=t.bit_length()
            if i not in b:b[i]=t;break
            t^=b[i]
    return len(b)
def modes(q,M=16,J=5):
    """Output and low-mode GF(2) ranks after cancelling additive row/column terms.
    Low rank uses zero extension of missing mixed entries in the partial tail.
    """
    if q.shape[1]!=75 or not 1<=J<=10 or M not in (8,16,32):raise ValueError('shape or layout')
    q=np.pad(np.asarray(q,'u1'),((0,0),(0,(-75)%J))).reshape(len(q),-1,J)
    z=((q[:,:,:,None]>>np.arange(6))&1).astype('u1').reshape(len(q),q.shape[1],-1)
    z[:,1:]=z[:,1:]^z[:,:-1]
    result=[]
    for k in range(z.shape[1]):
        d=z[:,k]
        x=np.zeros(((len(z)+M-1)//M,M,6*J),'u1')
        a=np.arange(len(z))
        x[a//M,a%M]=d^d[a//M*M]^d[a%M]^d[0]
        result.append((_rank(x.reshape(-1,6*J).T),_rank(x.transpose(1,0,2).reshape(M,-1))))
    return np.array(result,dtype=np.int64)
def carrier_stiffness(U,W,edges):
    """h_i and h_ij for independent two-body vectors."""
    v=np.asarray(U,'f8').reshape(*W.shape[:2],76)
    v=v/np.linalg.norm(v,axis=-1,keepdims=True)
    y=W.transpose(0,2,1)@((v@v.transpose(0,2,1))**2)@W
    h=np.maximum(0,np.sum((W@y)*W,axis=2).ravel())
    parents=np.eye(76);below=np.empty((75,76))
    for k in range(74,-1,-1):
        a,b=edges[k];parents[a]+=parents[b];below[k]=parents[a]
    return h,h[:,None]*(v.reshape(-1,76)**2@below.T)
