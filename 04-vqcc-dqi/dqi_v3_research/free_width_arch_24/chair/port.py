# SPDX-License-Identifier: Apache-2.0
"""Terminal involution between the companion and true unweighted numerator.
Only the supplied pair enters the transformation in either direction.
"""
from pathlib import Path
import sys,hashlib,json
import numpy as np
ROOT24=Path(__file__).resolve().parents[1]
LAB24=ROOT24.parent
sys.path.insert(0,str(LAB24/'free_width_arch_23'/'chair'))
import folded as work
from projection import m,ref,eq,mul,blank,br,read,digest,raw_sources,truncate,modprod,inverse_grid,divide_q,first,initial
from short import short
from placed import hmatrix
sys.path.insert(0,str(LAB24/'free_width_arch_20'/'chair'))
import linked as port20

def finish24(tag,v,extras):
    if '--fast' in sys.argv:return
    q=ROOT24/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=v,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,missing=extras))
    if '--replay' in sys.argv:assert read(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',tag,digest(q),flush=True)

def transform(d,t):
    # Both inputs have their literal X^h padding. There is no supplied h.
    p=blank(35,d.shape[1])
    assert d[35].all()
    for h,idx in ref.indexed(first(d)):
        i=35-h
        assert not t[:h,idx].any()
        if not i:continue
        f=d[h:,idx];g=t[h:,idx]
        z=short(f,g,(i+1)//2)
        assert not z[i:].any();z=z[:i]
        if h:
            extra=modprod(z,inverse_grid(f,h),h)
            u=br.prod(f,extra);u[:i]^=z
            z=divide_q(u,h)
        assert len(z)==i
        p[h:,idx]=z
    return p

def repack(d,g):
    f0=blank(*d.shape);g0=blank(*g.shape)
    for h,ix in ref.indexed(first(d)):
        a,b=d[h:,ix],g[h:,ix]
        if h&1:u,v=br.timesq(b,h//2+1),br.timesq(a,h//2)
        else:u,v=br.timesq(a,h//2),br.timesq(b,h//2)
        f0[:,ix]=u;g0[:,ix]=v
    return f0,g0

def output_words(d,p):
    # R12/word_core with the universal R15 exception handling.
    a=ref.ref.sqrt_table[d];b=a[1::2]
    u=ref.ref.sqrt_table[p]
    t=mul(u[-1],m.inv[b[-1]]);u[:34:2]^=mul(b[:-1],t)
    y0=np.vstack((u[:34:2],u[1:34:2]))
    x1,x2,y,k,cost=port20.nr.word_solve_ext(a[::2],b,y0,False)
    eq(x1,a[::2]);eq(x2,b)
    l=blank(35,len(t));l[-1]=t;l[:34:2]=y[:17];l[1:34:2]=y[17:]
    out=ref.dw.apply(d,l)
    return out

def restore_moments(d,p):
    # Independent reference, direct series expansion of P*/D* at infinity.
    # This check does not supply data to the inverse schedule.
    n=len(p[0]);y=blank(70,n);y[:35]=p[::-1]
    lead=m.inv[d[35]]
    for j in range(70):
        y[j]=mul(y[j],lead)
        width=min(69-j,35)
        if width:y[j+1:j+1+width]^=mul(d[34::-1][:width],y[j])
    return y

def one(raw):
    work.base.residue=work.fold
    f,g,real,stats=work.base.forward(raw)
    d,trimmed,h=ref.unpack_pair(f,g)
    eq(first(d),h);eq(real,35-h)
    p=transform(d,trimmed)
    # From this line the inverse depends only on d,p.
    rg=transform(d,p);ff,gg=repack(d,rg)
    back,hh,counts=work.base.reverse(ff,gg)
    eq(ff,f);eq(gg,g);eq(rg,trimmed);eq(hh,h);eq(raw,back)
    eq(restore_moments(d,p),raw)
    # The independent q^35-twisted numerator has degree <35.
    H=br.change(hmatrix(),raw)
    num=br.timesq(p,35)^br.prod(H,d)
    assert not num[35:].any()
    k=output_words(d,p)
    return d,p,k,h,np.vstack((f,g)),back

def batch(q,weighted_only=False):
    data,p_oracle=ref.dw.data()
    begin=0
    for name,input in raw_sources(q):
        if weighted_only and name!='weighted':
            if name in ('historical','directed'):begin+=len(input)
            continue
        if q and name=='weighted':
            # Match the direct nonzero scan reference subset in R10.
            actual=m.j.data6()[m.j.COHORTS['weighted']]
            ix=np.arange(0,len(actual),79)
            input=actual[ix]
        else:ix=np.arange(len(input))
        matched=0;roots=0
        sig={k:hashlib.sha256() for k in ('raw','FG','DP','DK','restored','padding')}
        rows=[];want=[]
        for start in range(0,len(input),4096):
            raw=input[start:start+4096,:70].T.astype(np.int32)
            d,p,k,h,fg,back=one(raw)
            if name in ('historical','directed','weighted'):
                ids=begin+ix[start:start+4096]
                expected=data[ids,:36].T.astype(np.int32)
                scale=mul(d[-1],m.inv[expected[-1]])
                assert scale.all()
                eq(d,mul(expected,scale));eq(p,mul(p_oracle[ids].T,scale))
                matched+=len(ids)
            roots+=int((35-h).sum())
            x=np.vstack((d,p));y=np.vstack((d,k))
            for key,v in zip(sig,(raw,fg,x,y,back,h[None,:]),strict=True):
                sig[key].update(m.j.canonical_bytes(v))
            if weighted_only:
                rows.append(x.T.astype(np.uint16));want.append(y.T.astype(np.uint16))
        if name in ('historical','directed','weighted'):begin+=len(input)
        dig={k:v.hexdigest() for k,v in sig.items()}
        if not q:
            old=read(LAB24/'free_width_arch_23'/'receipts'/'folded.json')['VERIFIED']['cohorts'][name]['hashes']
            for key in old:assert old[key]==dig[key],(key,name)
        status=dict(rows=len(input),reference_matches=matched,hashes=dig,incidences=roots,
                    failed_values=0,failed_roundtrip=0)
        print('VERIFIED',name,len(input),matched,roots,flush=True)
        yield name,status,(np.vstack(rows),np.vstack(want)) if weighted_only else None

def main():
    q='--fast' in sys.argv
    out={name:status for name,status,_ in batch(q)}
    assert out['directed']['rows']==664
    if q:return
    assert sum(t['rows'] for t in out.values())==103732
    assert sum(t['reference_matches'] for t in out.values())==103078
    finish24('port',dict(cohorts=out,rows=103732,reference_matches=103078,
                  scope='Raw moments to actual D*,P*, and inverse from D*,P* alone. Numeric word procedure.'),
                  ['physical construction of the variable-degree transformation','phase, workspace and qualification'])
if __name__=='__main__':main()
