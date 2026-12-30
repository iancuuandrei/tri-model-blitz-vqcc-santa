# SPDX-License-Identifier: Apache-2.0
"""Direct word state: two continuants and untouched q coefficients.
A leading-term Euclidean sweep transports only a short residue of the
cofactor, rescaled by a *public* power of X to avoid variable shifts.
"""
from pathlib import Path
import sys,json,hashlib
from functools import cache
from collections import Counter
import numpy as np
ROOT23=Path(__file__).resolve().parents[1]
LAB23=ROOT23.parent
sys.path.insert(0,str(LAB23/'free_width_arch_16'/'chair'))
import reciprocal as ref
from odd import blank,br,mp,eq,decode,first,eval_q,divide_q,inverse_unit,ext,initial
sys.path.insert(0,str(LAB23/'free_width_arch_22'/'chair'))
from central import m,read,digest,raw_sources
mul=m.mul
def finish23(tag,v,extras):
    if '--fast' in sys.argv:return
    q=ROOT23/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=v,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,HMR=None,missing=extras))
    if '--replay' in sys.argv:assert read(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',tag,digest(q),flush=True)

@cache
def modulus(k):return br.timesq(np.ones((1,1),np.int32),k)[:,0]
def shift(a,k,reverse=False):
    if k==1:
        if reverse:
            z=mul(m.inv[2048],a[0])
            return np.stack((z^a[1],z))
        return np.stack((br.D0[a[1]],a[0]^a[1]))
    p=modulus(k);v=np.zeros_like(a)
    if reverse:
        v[:-1]=a[1:]
        v^=mul(p[1:,None],mul(m.inv[p[0]],a[0]))
    else:
        v[1:]=a[:-1];v^=mul(p[:-1,None],a[-1])
    return v

def change(x,y,pick):
    if not pick.any():return x,y
    if pick.all():return y,x
    return np.where(pick,y,x),np.where(pick,x,y)

def residue(f,g,k,stats=None):
    """Q mod q^k in ordinary X coefficients.
    At row (A,d) track X^(i+1-d) times its coefficient of qG.
    The row with the high coefficient to remove is selected internally.
    """
    i=len(g);n=g.shape[-1]
    if i==0:return blank(2*k,n)
    deg=i+1
    a=br.timesq(g)[::-1].copy()
    b=blank(i+2,n);b[:-1]=f[::-1]
    u=blank(2*k,n);u[0]=1;v=np.zeros_like(u)
    da=np.full(n,deg,np.int32);db=da-1
    if stats is not None:
        stats['Euclid_calls']+=n
        stats['degree_reductions']+=n*(2*i+1)
        stats['retained_pairs']+=n*k
    # Retain the FIRST nonzero constant remainder. Continuing to reduce
    # the other row by that constant can add a multiple of F, invisible
    # modulo F but visible modulo q. The shorter cofactor is essential.
    constant=np.zeros(n,np.int32);saved=np.zeros_like(u)
    for _ in range(2*i+1):
        # A leading zero is removed without using the other row.
        # When a declared degree reaches 0, keep that row in place.
        pick=(da==0)|((db>0)&(a[0]!=0)&((b[0]==0)|(da<db)))
        a,b=change(a,b,pick);da,db=change(da,db,pick);u,v=change(u,v,pick)
        assert np.all((da>0)&((a[0]==0)|((da>=db)&(b[0]!=0))))
        t=mul(a[0],m.inv[b[0]])
        a[:-1]=a[1:]^mul(t,b[1:]);a[-1]=0
        u=shift(u^mul(t,v),k)
        da=da-1
        found=(constant==0)&(da==0)&(a[0]!=0)
        if found.any():
            constant[found]=a[0,found];saved[:,found]=u[:,found]
    assert not da.any() and not db.any()
    assert constant.all()
    out=mul(m.inv[constant],saved)
    for j in range(deg):out=shift(out,k,True)
    return out

def truncate(x,k):
    if len(x)<2*k:
        y=blank(2*k,x.shape[-1]);y[:len(x)]=x;return br.splitq(y,k)
    return br.splitq(x,k)[:2*k]
def inverse_grid(x,k):
    return inverse_unit(truncate(x,k),k)

def modprod(x,y,k):
    if len(y)>len(x):x,y=y,x
    return decode(truncate(br.prod(x,y),k))

def to_pair(x):
    if len(x)==1:return np.vstack((x,np.zeros_like(x)))
    return eval_q(x)

def step(f,g,d,e):
    return br.prod(f,d)^br.timesq(g,e+1),br.timesq(f,e)

def undo(ff,gg,e):
    f=divide_q(gg,e)
    if not e:d=ext(mp.reciprocal(to_pair(f)),to_pair(ff))
    else:
        k=e+1
        d=modprod(ff,inverse_grid(f,k),k)
    g=divide_q(ff^br.prod(f,d),e+1)
    return f,g,d

def supplied(h,f,g,k,log):
    # Return the window of L=F*(Q+F*Htail).
    t=residue(f,g,k,log)
    if k==1:
        z=to_pair(f)
        return ext(z,t^ext(z,h[:2]))
    inner=t^modprod(f,decode(h[:2*k]),k)
    return truncate(modprod(f,inner,k),k)

def reconstruct(f,g,d,e,k,log):
    # L=q^e/d if this is a block. For a terminal segment L=0.
    z=residue(f,g,k,log)
    if k==1:
        f0=mp.reciprocal(to_pair(f))
        if d is not None:z^=ext(f0,mp.reciprocal(d))
        return ext(f0,z)
    fi=inverse_grid(f,k)
    if d is not None:
        lo=inverse_grid(d,k-e)
        z^=modprod(fi,br.timesq(lo,e),k)
    return truncate(modprod(fi,z,k),k)

def forward(raw):
    n=raw.shape[1];h=br.change(initial(),raw)
    F=blank(36,n);G=blank(35,n);F[0]=1
    used=blank(1,n)[0];log=Counter()
    for i in range(35):
        loc=np.flatnonzero(used==i)
        if not len(loc):continue
        L=35-i;f=F[:i+1,loc];g=G[:i,loc]
        assert len(f)+len(g)+2*L==71
        log['clocks']+=len(loc);log['leading_zero']+=int((f[i]==0).sum())
        assert to_pair(f).any(0).all()
        w=supplied(h[2*i:2*i+2,loc],f,g,1,log)
        active=w.any(0)
        if active.any():
            d=mp.reciprocal(w[:,active])
            k=loc[active];a,b=step(f[:,active],g[:,active],d,0)
            F[:i+2,k]=a;G[:i+1,k]=b;used[k]+=1;log['simple']+=len(k)
        rest=loc[~active]
        if len(rest):
            # The full suffix is inspected only on the zero branch in
            # this word model. A gate implementation must account for it.
            v=supplied(h[2*i:,rest],F[:i+1,rest],G[:i,rest],L,log)
            assert not v[:2].any()
            for e,columns in ref.indexed(first(v)//2):
                k=rest[columns]
                if e==L:
                    # Pad into the R16 terminal pair without recording m.
                    a=F[:i+1,k];b=G[:i,k]
                    if L%2:a,b=br.timesq(b,L//2+1),br.timesq(a,L//2)
                    else:a,b=br.timesq(a,L//2),br.timesq(b,L//2)
                    F[:,k]=a;G[:,k]=b;log['stopped']+=len(k)
                else:
                    width=2*e+1;assert 3<=width<=L
                    d=inverse_unit(v[2*e:2*width,columns],e+1)
                    a,b=step(F[:i+1,k],G[:i,k],d,e)
                    F[:i+width+1,k]=a;G[:i+width,k]=b
                    used[k]+=width;log['jump_'+str(width)]+=len(k)
    return F,G,used,log

@cache
def uninitial():return m.gauss(initial())

def reverse(F,G):
    a,b,pad=ref.unpack_pair(F,G)
    n=len(pad);at=35-pad
    f=blank(36,n);g=blank(35,n);h=blank(70,n)
    log=Counter()
    for z,loc in ref.indexed(pad):
        i=35-z
        f[:i+1,loc]=a[z:,loc];g[:i,loc]=b[z:,loc]
        if z:h[2*i:,loc]=reconstruct(f[:i+1,loc],g[:i,loc],None,None,z,log)
    for j in range(35,0,-1):
        k=np.flatnonzero(at==j)
        if not len(k):continue
        gg=br.splitq(g[:j,k],j//2)
        assert gg.any(0).all()
        for e,columns in ref.indexed(first(gg)//2):
            loc=k[columns];width=2*e+1;i=j-width;assert i>=0
            x,y,d=undo(f[:j+1,loc],g[:j,loc],e)
            h[2*i:2*j,loc]=reconstruct(x,y,d,e,width,log)
            f[:i+1,loc]=x;g[:i,loc]=y;at[loc]=i
    assert not at.any() and (f[0]==1).all()
    return br.change(uninitial(),h),pad,log

def main():
    q='--fast' in sys.argv
    ref16=read(LAB23/'free_width_arch_16'/'receipts'/'reciprocal.json')['VERIFIED']['cohorts']
    out={}
    for name,src in raw_sources(q):
        if q and name in ('directed','synthetic'):src=src[::5]
        sig={k:hashlib.sha256() for k in ('raw','FG','restored','padding')}
        a=Counter();b=Counter()
        for start in range(0,len(src),4096):
            raw=src[start:start+4096,:70].T.astype(np.int32)
            f,g,used,log=forward(raw)
            restored,pad,rlog=reverse(f,g)
            if q or name=='synthetic':
                oracle,_,deg=ref.all_digits(raw);aa,bb=ref.balanced(oracle)
                eq(aa,f);eq(bb,g);eq(used,deg)
            eq(raw,restored);eq(pad,35-used)
            a.update(log);b.update(rlog)
            for k,v in zip(sig,(raw,np.vstack((f,g)),restored,pad[None,:])):
                sig[k].update(m.j.canonical_bytes(v))
        marks={k:v.hexdigest() for k,v in sig.items()}
        other=ref16[{'missed_draws':'holdout','synthetic':'long_jumps'}.get(name,name)]
        if not q and name!='synthetic':
            for key in ('raw','FG','padding'):assert marks[key]==other['hashes'][key],(name,key)
        assert marks['raw']==marks['restored']
        out[name]=dict(rows=len(src),forward=dict(a),backward=dict(b),hashes=marks,failed=0)
        print('VERIFIED',name,len(src),dict(a),flush=True)
    if q:return
    assert sum(x['rows'] for x in out.values())==103732
    finish23('projection',dict(cohorts=out,rows=103732,word_boundary_F=71,word_boundary_bits=852,
             scope='Direct F,G and unread suffix. No digit tape or flag enters the inverse.'),
             ['pointwise readout of the reciprocal amplitude','joint gate schedule and temporary storage',
             'cost and phase of all arithmetic and decisions','complete score and verification'])
if __name__=='__main__':main()
