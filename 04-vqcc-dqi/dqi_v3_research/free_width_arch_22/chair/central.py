# SPDX-License-Identifier: Apache-2.0
"""A conjugate central coefficient from a single polynomial.
Original for fixed DQI. Arithmetic, conjugate charts and samples imported
read-only from R14 and R17. Does not read the previous q-digit oracle.
"""
import json,sys,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
ROOT22=Path(__file__).resolve().parents[1]
LAB22=ROOT22.parent
sys.path.insert(0,str(LAB22/'free_width_arch_17'/'chair'))
import power_four as old
m=old.m
prod,zero,equal,times,square,rev,inv=m.prod,m.zero,m.equal,m.times,m.square,m.rev,m.reciprocal
read,digest=old.read,old.digest

def finish22(tag,data,extra,**fields):
    if '--fast' in sys.argv:return
    q=ROOT22/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=data,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,missing=extra,**fields))
    if '--replay' in sys.argv:assert read(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',tag,digest(q),flush=True)

def unit(n):
    w=zero(2,n);w[0]=1;return w

def invert(a):
    # Invert to the supplied precision. Also used for inverse encoding.
    v=zero(*a.shape);v[0]=inv(a[0])
    for j in range(1,len(a)):
        v[j]=times(v[0],np.bitwise_xor.reduce(times(v[:j],a[j:0:-1]),axis=0))
    return v

def digit(x,e,decode=False):
    if e==0:return x
    n=e+1
    return m.linear(m.chart(n,2*e+1)[int(not decode)],x.reshape(2*n,-1)).reshape(n,2,-1)

def central(x,g,i,k,skip=False):
    # g_j is the SQUARE of F_j. The negative positions are logical
    # references to existing words, not additional inputs.
    j=np.arange(int(skip),i+1)
    if not len(j):return zero(2,x.shape[-1])
    indices=i+k-2*j
    z=x[np.where(indices<0,-1-indices,indices)]
    z[indices<0,0]^=z[indices<0,1]
    return np.bitwise_xor.reduce(times(g[int(skip):],z),axis=0)

def update(F,G,i,e,u):
    h=2*e+1
    d=np.concatenate((u,rev(u[::-1])))
    f=prod(d,F)
    if i:f[e+1:e+1+i]^=G
    g=zero(i+h,2,len(u[0,0]))
    g[e:e+i+1]=F
    equal(f,rev(f[::-1]));equal(g,rev(g[::-1]))
    assert f[0].any(0).all()
    return f,g

def walk(x,reverse=False,save=None):
    lanes=x.shape[-1];out=zero(*x.shape)
    F=zero(36,2,lanes);G=zero(35,2,lanes)
    F[0]=unit(lanes)
    pos=zero(lanes);stats=Counter()
    for i in range(35):
        batch=np.flatnonzero(pos==i)
        if not len(batch):continue
        L=35-i
        f=F[:i+1,:,batch];g=square(f)
        if reverse:
            length=m.zero_run(x[i:,:,batch])
        else:
            length=zero(len(batch))
            live=np.arange(len(batch))
            for k in range(L):
                if not len(live):break
                c=central(x[...,batch[live]],g[...,live],i,k)
                if save is not None and not k:save(i,batch[live],f[...,live],x[...,batch[live]],c)
                live=live[~c.any(0)];length[live]+=1
        for e,loc in m.partition(length):
            idx=batch[loc]
            r=g[...,loc]
            if e==L:
                stats['stops']+=len(idx)
                if reverse:
                    z=inv(r[0])
                    for k in range(L):
                        out[i+k][:,idx]=times(z,central(out[...,idx],r,i,k,True))
                continue
            h=2*e+1;assert h<=L
            if reverse:
                u=digit(x[i+e:i+h,:,idx],e,True)
                a=invert(u);z=inv(r[0])
                for k in range(h):
                    v=central(out[...,idx],r,i,k,True)
                    if k>=e:v^=a[k-e]
                    out[i+k][:,idx]=times(z,v)
            else:
                a=np.stack([central(x[...,idx],r,i,k) for k in range(e,h)])
                u=invert(a)
                out[i+e:i+h,:,idx]=digit(u,e)
            z,w=update(f[...,loc],G[:i,:,idx],i,e,u)
            F[:i+h+1,:,idx]=z;G[:i+h,:,idx]=w
            pos[idx]+=h
            stats[str(h)]+=len(idx)
    return out,pos,stats

def raw_sources(q):
    data=m.j.data6()
    for name in ('historical','directed','missed_draws','synthetic','weighted'):
        source=m.missed().T if name=='missed_draws' else m.synthetic().T if name=='synthetic' else data[m.j.COHORTS[name]]
        if q and name=='weighted':source=source[-128:]
        yield name,source

def main():
    q='--fast' in sys.argv
    ref=read(old.R13/'receipts'/'odd.json')['VERIFIED']['cohorts']
    out={};full=hashlib.sha256();weighted=hashlib.sha256()
    for name,src in raw_sources(q):
        hashes={k:hashlib.sha256() for k in ('raw','tape','restored')}
        events=Counter();hist=Counter();accepted=0
        for j in range(0,len(src),2048):
            raw=src[j:j+2048,:70].T.astype(np.int32)
            x=m.linear(m.inputs()[0],raw).reshape(35,2,-1)
            y,degree,a=walk(x)
            z,prior,b=walk(y,True)
            equal(x,z);equal(degree,prior);assert a==b
            restored=m.linear(m.inputs()[1],z.reshape(70,-1));equal(raw,restored)
            for k,v in zip(hashes,(raw,y,restored),strict=True):
                hashes[k].update(m.j.canonical_bytes(v.reshape(70,-1)))
            events.update(a);hist.update(map(int,degree))
            if name in ('historical','directed','weighted'):
                keep=y.any(1).sum(axis=0)==degree
                y[:4]=x[:4]
                sample=m.j.canonical_bytes(y.reshape(70,-1)[:,keep])
                full.update(sample);accepted+=int(keep.sum())
                if name=='weighted':weighted.update(sample)
        sig={k:v.hexdigest() for k,v in hashes.items()}
        for k in sig:
            if not (q and name=='weighted'):
                assert ref[name]['hashes'][k]==sig[k],(name,k,ref[name]['hashes'][k],sig[k])
        out[name]=dict(rows=len(src),accepted=accepted,blocks=dict(events),hashes=sig,
                       degree=m.summary(hist),failed=0)
        print('VERIFIED',name,len(src),accepted,dict(events),flush=True)
    total=sum(doc['rows'] for doc in out.values())
    if q:return
    assert total==103732
    ports={}
    for tag,h in [('joint_four',full),('joint_four_dense',weighted)]:
        physical=read(old.R14/'receipts'/(tag+'.json'))['VERIFIED']['physical']
        assert physical['input_sha']==h.hexdigest(),tag
        ports[tag]=dict(rows=physical['rows'],input_sha=h.hexdigest())
    finish22('central',dict(cohorts=out,total=total,ports=ports,
        scope='Numerator-free q extraction and its inverse from q digits alone. Word tests.'),
        ['simultaneous live prefix and locator workspace','physical branching for long jumps','global gate cost and qualification'],
        exact_Q=None,exact_T=None,HMR=None)
if __name__=='__main__':main()
