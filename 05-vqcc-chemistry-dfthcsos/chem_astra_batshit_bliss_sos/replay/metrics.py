# SPDX-License-Identifier: Apache-2.0
"""Independent packed diagnostic for training. Official admission uses unmodified verify.py."""
from raw import *
from scipy.optimize import linear_sum_assignment
import json
from strict.chem import tree,encode,decode

def write(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')

def unpack_words(z,bro):
    u=decode(z['angle_words']*(np.pi/2**(bro-1)),z['tree_edges'])
    return u[:n],u[n:].reshape(z['U'].shape)

def basis(u):
    return u[...,i]*u[...,j]*fac

def buildX(u,w):
    return (w.transpose(0,2,1)@basis(u)).reshape(-1,len(i))

def assign(v,h):
    d,e=np.linalg.eigh(h)
    a,b=linear_sum_assignment(-abs(v@e))
    return d[b],e[:,b]

def cost(h,x,w,offset,g0,v=None):
    hp=h-unpack(offset.ravel()@x)
    eig,Q=np.linalg.eigh(hp)
    if v is not None:
        p=linear_sum_assignment(-abs(v@Q))[1]
        e1=float(np.linalg.norm((v.T*eig[p])@v-hp))
    else:e1=None
    lam1=abs(eig).sum()
    wb=offset+w.sum(1)
    lam2=np.square(abs(wb)+abs(w).sum(1)).sum()/4
    gap=g0+lam1-eig.sum()+.5*np.square(offset).sum()
    stiff=2*lam2-.5*np.square(offset).sum()
    return dict(error_1=e1,Lambda=lam1+lam2,Lambda1=lam1,Lambda2=lam2,positive=np.maximum(eig,0).sum(),
                slack=stiff,E_gap=gap,lambda_eff=np.sqrt(max(0,gap*(2*(lam1+lam2)-gap))))
def diagnose(z,bro=7,f=None):
    if f is None:f=np.load('reference.npz')
    v,u=unpack_words(z,bro)
    w=z['W']
    offset=z['H2_I']-w.sum(1)
    x=buildX(u,w)
    report=cost(f['a'],x,w,offset,float(f['g0']),v)
    report.update(error_2=np.linalg.norm(x.T@x-f['v']),shape=list(w.shape),bits=bro,
                  mixed=rank_table(z['angle_words'],bro))
    report['sum_r']=int(sum(report['mixed']))
    report['passed_screen']=bool(max(report['error_1'],report['error_2'])<=.02 and report['E_gap']>3.914898 and report['E_gap']<2*report['Lambda'] and report['Lambda']>49)
    return report

def deltas(table,J=5):
    q=np.pad(table,((0,0),(0,(-table.shape[1])%J))).reshape(len(table),-1,J).transpose(1,0,2).copy()
    q[1:]^=q[:-1]
    return q

def gf2rank(X):
    r={}
    for col in X:
        a=int.from_bytes(np.packbits(col,bitorder='little').tobytes(),'little')
        while a:
            p=a.bit_length()
            if p not in r:
                r[p]=a
                break
            a^=r[p]
    return len(r)
def rank_table(table,bro,J=5,L=16):
    out=[]
    for d in deltas(table,J):
        row=d[:len(d)//L*L].reshape(-1,L,J)
        v=row^row[:1]^row[:,:1]^row[:1,:1]
        # Include every nonreference low point of a partial bank.
        if len(d)%L:
            tail=d[len(row)*L:]
            v=np.vstack((v.reshape(-1,J),tail^tail[:1]^row[0,:len(tail)]^row[0,:1]))
        q=(v.reshape(-1,J,1)>>np.arange(bro))&1
        out.append(gf2rank(q.reshape(-1,J*bro).T))
    return out

def save_table(name,words,edges,w,off,bro):
    d=dict(ref.load_fixed_shifts())
    d.update(angle_words=words.astype(np.int64),tree_edges=edges.astype(np.int64),W=w,H2_I=off+w.sum(1),
             U=decode(words[n:]*(np.pi/2**(bro-1)),edges).reshape(*w.shape[:2],n))
    np.savez(name,**d)
    report=diagnose(d,bro)
    print(name,report,flush=True)
    write(str(name)+'.json',report)
    return report

if __name__=='__main__':
    f=np.load('reference.npz')
    print('numpy',np.__version__,'g0',f['g0'])
    z=dict(np.load('strict/inherited/guarded.npz'))
    report=diagnose(z)
    write('guarded.json',report)
    print(report)
    v,u=unpack_words(z,7)
    w=z['W']
    off=z['H2_I']-w.sum(1)
    x=buildX(u,w)
    h=f['a']-unpack(off.ravel()@x)
    ev,Q=assign(v,h)
    print('eigenvalues',ev)
    tr=w.sum(1)
    print('sign conflicts:',(tr*z['H2_I']>0).sum(),'weight defect',np.max(abs(w).sum(1)-abs(tr)))
    d=f['d']
    rank_tail=np.sqrt(np.cumsum(d[::-1]**2)[::-1])
    lb=np.sqrt(-float(f['g0'])*3.914898)
    write('bound.json',dict(g0=float(f['g0']),lambda_eff_lower=lb,guarded_pct_limit=100*(1-lb/report['lambda_eff']),
        minimal_RC=int(np.where(rank_tail<=.02)[0][0]),rank289=rank_tail[289],rank290=rank_tail[290],
        threshold_limits={str(c):dict(guarded=(c/405/report['lambda_eff']-6422)/2,optimistic=(c/405/lb-6422)/2) for c in (243995920,243996000,215000000)}))
