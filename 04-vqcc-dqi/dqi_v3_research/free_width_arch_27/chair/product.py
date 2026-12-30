# SPDX-License-Identifier: Apache-2.0
"""Store Y=UV. Only the lower half of U is formed. Reversible q-digit order.
Fixed public DQI benchmark. The lane partitions below are word-level control.
"""
from pathlib import Path
from collections import Counter
import sys,importlib.util,hashlib,json
import numpy as np
ROOT27=Path(__file__).resolve().parents[1]
LAB=ROOT27.parent
sys.path.insert(0,str(LAB/'free_width_arch_25'/'chair'))
from inverted import P,checksum,eq,j,read25
from direct import seq as moments
file=LAB/'free_width_arch_23'/'neon_local'/'check.py'
assert checksum(file)=='8237effe49d210cdfdcd03cb2052f95d198f7cfef9a1a03fe746e8be764ee993'
spec=importlib.util.spec_from_file_location('dqi27_qa',file)
B=importlib.util.module_from_spec(spec);spec.loader.exec_module(B)
Z=np.int32
zero,mul,sq,kap,qmul,qinv=B.zero,B.mul,B.sq,B.kap,B.qmul,B.qinv
part,order=B.partition,B.q_zero_run
prod,iv=B.poly_qmul_trunc,B.poly_qinv_trunc
def finish(tag,v,**extra):
    if '--fast' in sys.argv:return
    q=ROOT27/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=v,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,**extra))
    if '--replay' in sys.argv:assert json.loads(q.read_text('utf-8-sig'))==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',tag,checksum(q),flush=True)

def tri(x,f,divide):
    if not len(x):return
    assert len(f) and f[0].any(0).all()
    z=qinv(f[0]) if divide else f[0]
    for i in (range(len(x)) if divide else range(len(x)-1,-1,-1)):
        if divide:x[i]=qmul(x[i],z)[0]
        r=min(len(f),len(x)-1-i)
        if r:
            x[i+1:i+1+r,0]^=mul(f[:r,1],x[i,1])
            t=min(len(f)-1,r)
            if t:x[i+1:i+1+t]^=qmul(f[1:1+t],x[i])[0]
        if not divide:x[i]=qmul(x[i],z)[0]

def square_digit(w,f):
    # w^2 f = (a^2+(2048+X)b^2) f mod q + q b^2 conjugate(f).
    z=sq(w)
    z[...,0,:]^=kap[z[...,1,:]]
    r=qmul(z,f)[0]
    carry=mul(f,z[...,1:2,:])
    carry[...,0,:]^=carry[...,1,:]
    return r,carry

def shear(w,f,offset,first,asc):
    # Toggle only targets >= first by q^offset f*w^2. The source of
    # every such term strictly precedes its destination.
    if not len(f) or offset>=len(w):return
    count=(len(w)-offset+1)//2
    for i in (range(count) if asc else range(count-1,-1,-1)):
        k=2*i+offset
        start=max(0,first-k-1);stop=min(len(f),len(w)-k)
        if start>=stop:continue
        lo,hi=square_digit(w[i],f[start:stop])
        a=max(first-k,start)
        if a<stop:
            assert k+a>i
            w[k+a:k+stop]^=lo[a-start:]
        b=min(len(w)-k-1,stop)
        if b>start:
            assert k+1+start>i
            w[k+1+start:k+1+b]^=hi[:b-start]

def high(y,d,k):
    # Only the unoverwritten high half is a target.
    for i,a in enumerate(d):
        h,l=square_digit(y[:k],a)
        for t,v in ((i,h),(i+1,l)):
            m=max(0,(k-t+1)//2)
            dst=y[t+2*m::2]
            assert m+len(dst)<=k and (not len(dst) or t+2*m>=k)
            dst^=v[m:m+len(dst)]

def step(f,g,y,e,undo=False,fn=None,d=None):
    n=len(y);r=e+1;h=2*e+1;k=(n+1)//2
    assert n>=r and k>=r
    if not undo:
        assert y[0].any(0).all()
        tri(y[:k],f,False)
        shear(y[:k],g,r,r,True)
        d=iv(prod(f,y[:r],r),r)
        fn,_=B.fg_step_q(f,g,d,e)
    else:
        y[:r]=iv(fn,r)
        eq(prod(d,f,r),fn[:r])
        tri(y[r:k],f,False)
        shear(y[:k],fn,0,r,True)
    high(y,d,k)
    if not undo:
        shear(y[:k],fn,0,r,False)
        tri(y[r:k],f,True)
        # At the join, d was written in place of W[:r], with known f.
        y[:r]=d
    else:
        shear(y[:k],g,r,r,False)
        tri(y[:k],f,True)
    return fn,d

def forward(H):
    n=H.shape[-1]
    F=zero(19,2,n);F[0,0]=1;G=zero(18,2,n)
    Y=H.copy();pos=zero(n);stats=Counter()
    for i in range(35):
        loc=np.flatnonzero(pos==i)
        if not len(loc):continue
        L=35-i
        for e,w in part(order(Y[:L,:,loc])):
            ids=loc[w];m=len(ids)
            f=F[:i//2+1,:,ids];g=G[:(i+1)//2,:,ids]
            assert f[0].any(0).all()
            F[:,:,ids]=0;G[:,:,ids]=0
            stats[f'{i}/{e}']+=m
            if e==L:
                a=L//2
                if L%2:
                    F[a+1:a+1+len(g),:,ids]=g;G[a:a+len(f),:,ids]=f
                else:
                    F[a:a+len(f),:,ids]=f;G[a:a+len(g),:,ids]=g
                pos[ids]=35;continue
            u=2*e+1
            assert u<=L
            buf=Y[e:L,:,ids].copy()
            fn,d=step(f,g,buf,e)
            assert not fn[(i+u)//2+1:].any()
            F[:(i+u)//2+1,:,ids]=fn[:(i+u)//2+1];G[e:e+len(f),:,ids]=f
            eq(d,buf[:e+1])
            Y[:,:,ids]=0;Y[:L-u,:,ids]=buf[e+1:]
            pos[ids]+=u
    assert (pos==35).all() and not Y.any()
    return B.q_unpack_words(F[:18],36),B.q_unpack_words(G[:18],35),stats

def reverse(a,b):
    # Reconstruct the controls entirely from the terminal pair.
    n=a.shape[1];F=B.q_pack_words(a,18);G=B.q_pack_words(b,18)
    Y=zero(35,2,n);stats=Counter()
    u,v=order(F),order(G)
    pad=2*np.minimum(u,v)+(u>v).astype(Z)
    assert np.all(pad<=35)
    pos=35-pad
    for p,ids in part(pad):
        if not p:continue
        stats[f'{35-p}/{p}']+=len(ids);r=p//2
        if p%2:f=G[r:,:,ids];g=F[r+1:,:,ids]
        else:f=F[r:,:,ids];g=G[r:,:,ids]
        F[:,:,ids]=0;G[:,:,ids]=0
        F[:len(f),:,ids]=f;G[:len(g),:,ids]=g
    for i in range(35,0,-1):
        loc=np.flatnonzero(pos==i)
        if not len(loc):continue
        for e,w in part(order(G[:(i+1)//2,:,loc])):
            ids=loc[w];L=35-i;h=2*e+1;prev=i-h
            assert prev>=0
            stats[f'{prev}/{e}']+=len(ids)
            fn=F[:i//2+1,:,ids];f=G[e:e+prev//2+1,:,ids]
            d=prod(fn,iv(f,e+1),e+1)
            p=prod(d,f,max(len(fn),len(f)+e+1));p[:len(fn)]^=fn
            assert not p[:e+1].any() and not p[e+1+(prev+1)//2:].any()
            g=p[e+1:e+1+(prev+1)//2]
            buf=zero(L+e+1,2,len(ids));buf[e+1:]=Y[:L,:,ids]
            step(f,g,buf,e,True,fn,d)
            assert buf[0].any(0).all()
            Y[:,:,ids]=0;Y[e:L+h,:,ids]=buf
            F[:,:,ids]=0;G[:,:,ids]=0;F[:len(f),:,ids]=f;G[:len(g),:,ids]=g
            pos[ids]=prev
    assert not pos.any() and not G.any()
    F[0,0]^=1;assert not F.any()
    return Y,stats
def cohorts(quick):
    for name,val in sorted(P.raw_sources(quick),key=lambda p:int(p[0]!='weighted')):
        if name=='weighted' and quick:val=j.data6()[j.COHORTS['weighted']][::79]
        yield name,val[:,:70]
    items=[]
    for rec in read25('further')['examples']:
        x=np.array(rec['roots'],Z)[:,None]
        items.append(moments(x,np.arange(1,len(x)+1,dtype=Z)[:,None]).T)
    yield 'extra',np.vstack(items)

def main():
    q='--fast' in sys.argv
    _,lin,back=B.h_matrices();info={}
    sig=hashlib.sha256();raw_hash=hashlib.sha256();keys=read25('inverted')['cohorts']
    for name,data in cohorts(q):
        hashs={z:hashlib.sha256() for z in ('original','reverse','FG','DP','restored')}
        stats=Counter()
        for start in range(0,len(data),4096):
            raw=data[start:start+4096].T.astype(Z);n=raw.shape[-1]
            H=B.linear_mat(lin,raw[::-1]).reshape(35,2,n)
            F,G,events=forward(H);stats.update(events)
            H2,decoded=reverse(F,G)
            assert events==decoded
            eq(H,H2)
            recovered=B.linear_mat(back,H2.reshape(70,n))[::-1];eq(raw,recovered)
            # Exit into R24/R26 from the actual F,G values. No lookup.
            d,f,h=P.ref.unpack_pair(F,G)
            p=P.transform(d,f)
            eq(P.restore_moments(d,p),raw[::-1])
            g2=P.transform(d,p)
            a,b=P.repack(d,g2);eq(a,F);eq(b,G)
            sig.update(j.canonical_bytes(np.vstack((d,p))))
            raw_hash.update(j.canonical_bytes(raw))
            for k,v in zip(hashs,(raw,raw[::-1],np.vstack((a,b)),np.vstack((d,p)),recovered)):
                hashs[k].update(j.canonical_bytes(v))
            if name=='weighted':print('VERIFIED weighted',start+n,flush=True)
        got={k:r.hexdigest() for k,r in hashs.items()}
        assert got['original']==got['restored']
        if not q and name!='extra':
            for k,t in got.items():assert t==keys[name]['hashes'][k],(k,name)
        info[name]=dict(rows=len(data),hashes=got,events=dict(sorted(stats.items())),failed_value=0,failed_return=0)
        print('VERIFIED',name,len(data),len(stats),flush=True)
    total=sum(x['rows'] for x in info.values())
    if not q:
        assert total==103737
        prices=json.loads((LAB/'free_width_arch_26'/'receipts'/'hybrid_scan.json').read_text('utf-8-sig'))['VERIFIED']
        assert sig.hexdigest()==prices['physical']['input_sha'] and raw_hash.hexdigest()==prices['raw_sha']
    finish('product',dict(rows=total,cohorts=info,data_words_at_boundary=71,largest_W_digits=18,DP_sha=sig.hexdigest(),raw_sha=raw_hash.hexdigest(),
       pivot_source=checksum(file),scope='Word schedule Y=UV. Array sizes for verification do not bound gate workspace.'),
       missing=['low triangular update and pivot synthesis on gates','coherent odd jumps, final involution, full assembly and independent qualification'])
if __name__=='__main__':main()
