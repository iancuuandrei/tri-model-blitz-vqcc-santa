# SPDX-License-Identifier: Apache-2.0
"""A mixed four-jet interface without the Euler prefix registers.
R14/max_foldjet supplies the four-clock frames and branch arithmetic.
The power sequence for a principal unit comes from R10/max_adapt.
No receipt of a word test is a gate or space claim.
"""
from pathlib import Path
import sys,importlib.util,hashlib,json
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT.parent
R14=LAB/'free_width_arch_14'
R13=LAB/'free_width_arch_13'
def read(q):return json.loads(q.read_text(encoding='utf-8-sig'))
def digest(q):return hashlib.sha256(q.read_bytes()).hexdigest()
def get_fold():
    base=R14/'max_foldjet'
    row=read(R14/'COUNCIL.json')['max_foldjet']
    assert row['replayed'] and digest(base/'check.py')==row['script_sha256']
    assert digest(base/'receipt.json')==row['receipt_sha256']
    sp=importlib.util.spec_from_file_location('dqi_four_odd',base/'check.py')
    module=importlib.util.module_from_spec(sp);sp.loader.exec_module(module)
    return module
m=get_fold()
times,square,equal,inv,rev=m.times,m.square,m.equal,m.reciprocal,m.rev
def finish(tag,ver,proj):
    assert not proj['build'] and proj['net_saving'] is None and proj['new_score'] is None
    if '--fast' in sys.argv:return
    q=ROOT/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=ver,PROJECTED=proj)
    if '--replay' in sys.argv:assert read(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',tag,digest(q),flush=True)

def head(x,back=False):
    """Word version of the four R14 clocks, including first jumps."""
    z=x.copy()
    for i in (range(3,-1,-1) if back else range(4)):
        hits=(~z[i-2].any(0))&z[i-1].any(0) if i>=2 else np.zeros(x.shape[-1],bool)
        if i==2:z[3,:,hits]^=(rev(z[2])^z[1])[:,hits].T
        use=np.flatnonzero(z[i].any(0)&~hits)
        if not len(use):continue
        row=z[i:,:,use]
        if i!=3:assert row.shape==(4-i,2,len(use))
        v=inv(row[0]);w=square(v)
        if not back:
            b=row[1].copy() if i<=2 else None
            if i<=1:row[2]^=times(v,square(b))
            if i==0:row[3]^=times(square(times(v,b)),b)
            if i<=2:row[1:]=times(w,row[1:]);row[1]^=rev(v)
        else:
            if i<=2:row[1]^=rev(row[0]);row[1:]=times(w,row[1:])
            if i<=1:row[2]^=times(row[0],square(row[1]))
            if i==0:row[3]^=times(square(times(row[0],row[1])),row[1])
        row[0]=v;z[i:,:,use]=row
    return z

def stage(x,p,back=False):
    # Constant term 1 is implicit. Each higher slot only reads earlier
    # positive slots. The op is its own inverse with order reversed.
    n=len(x)
    for i in (range(2,n) if back else range(n-1,1,-1)):
        k=i//p
        if not k:continue
        indices=np.arange(1,k+1)
        v=x[indices]
        for _ in range(p.bit_length()-1):v=square(v)
        h=i-p*indices
        if h[-1]==0:
            x[i]^=v[-1];v=v[:-1];h=h[:-1]
        if len(h):x[i]^=np.bitwise_xor.reduce(times(x[h],v),axis=0)

def chart(x,c,d,top,enter):
    # z0 = c0*x0 + d0, positive coordinates become (c*x+d)/z0.
    # Leave x0 itself in place. The other direction uses the same
    # short coefficient frame with the opposite order and scaling.
    if enter:
        val=inv(top)
        for i in range(len(x)-1,0,-1):
            t=times(c[0],x[i])
            if i<len(d):t^=d[i]
            w=min(i,len(c)-1)
            if w:t^=np.bitwise_xor.reduce(times(c[1:w+1],x[i-w:i][::-1]),axis=0)
            x[i]=times(t,val)
    else:
        ci=inv(c[0])
        for i in range(1,len(x)):
            t=times(x[i],top)
            if i<len(d):t^=d[i]
            w=min(i,len(c)-1)
            if w:t^=np.bitwise_xor.reduce(times(c[1:w+1],x[i-w:i][::-1]),axis=0)
            x[i]=times(t,ci)

def direct(t,frame,backwards=False,watch=None,literal=False):
    a,b,c,d=frame
    assert not a[0].any()
    # cU+a=1/(cP+d). Keep the original constant through every power.
    # When undoing, the two affine offsets swap roles.
    if backwards:a,d=d,a
    z=times(c[0],t[0])^d[0]
    zi=inv(z)
    powers=[p for p in (2,4,16) if p<len(t)]
    chart(t,c,d,z,True)
    # Store canonical 1/z in slot zero across the power sweeps so both
    # directions show exactly the same states at their boundaries.
    t[0]=z if backwards else zi
    if watch:watch('unit',t)
    for p in (powers[::-1] if backwards else powers):
        stage(t,p,backwards)
        if watch:watch('layer'+str(p),t)
    t[0]=times(zi^a[0],inv(c[0]))
    chart(t,c,a,zi,False)
    if watch:watch('output',t)
m.transform=direct

def forward(raw):
    mixed,pos,counts,spans=m.forward(raw)
    q=mixed[:4].copy();q[:2]=m.pair(q[:2])
    mixed[:4]=head(q,True)
    return mixed,pos,counts,spans

def back(mixed):
    t=mixed.copy()
    t[2:4]=head(t[:4])[2:]
    return m.backward(t)

def main():
    q='--fast' in sys.argv
    ref=read(R13/'receipts'/'odd.json')['VERIFIED']['cohorts']
    data=m.j.data6();parts={}
    h_all=hashlib.sha256();h_weighted=hashlib.sha256()
    for name in ('historical','directed','missed_draws','synthetic','weighted'):
        source=m.missed().T if name=='missed_draws' else m.synthetic().T if name=='synthetic' else data[m.j.COHORTS[name]]
        if q and name=='weighted':source=source[-128:]
        hashs={k:hashlib.sha256() for k in ('raw','tape','mixed4','restored')}
        accepted=0;events=Counter();hist=Counter()
        for i in range(0,len(source),2048):
            raw=source[i:i+2048,:70].T.astype(np.int32)
            x,m0,stats,spans=forward(raw);restored,m1,stats1,spans1=back(x)
            equal(m0,m1);equal(restored,raw);assert spans==spans1 and stats==stats1
            jet=m.linear(m.inputs()[0][:8],raw)
            equal(jet,x[:4].reshape(8,-1))
            t=x.copy();t[:4]=head(t[:4])
            equal(t[:2],m.pair(x[:2]))
            for k,v in zip(hashs,(raw,t,x,restored)):hashs[k].update(m.j.canonical_bytes(v.reshape(70,-1)))
            if name in ('historical','directed','weighted'):
                simple=t.any(axis=1).sum(axis=0)==m0
                accepted+=int(simple.sum())
                row=m.j.canonical_bytes(x.reshape(70,-1)[:,simple]);h_all.update(row)
                if name=='weighted':h_weighted.update(row)
            events.update(stats);hist.update(spans)
        dig={k:v.hexdigest() for k,v in hashs.items()}
        assert dig['raw']==dig['restored']
        if not q or name!='weighted':
            for key in ('raw','tape','restored'):assert dig[key]==ref[name]['hashes'][key],(name,key)
            assert m.summary(hist)==ref[name]['histogram']
        parts[name]=dict(rows=len(source),accepted_R14=accepted,sha=dig,schedule=dict(events),hist=m.summary(hist),failed=0)
        print('VERIFIED',name,len(source),accepted,dict(events),flush=True)
    if q:return
    total=sum(x['rows'] for x in parts.values());assert total==103732
    ports={}
    for s,h in [('joint_four',h_all),('joint_four_dense',h_weighted)]:
        physical=read(R14/'receipts'/(s+'.json'))['VERIFIED']['physical']
        assert physical['input_sha']==h.hexdigest(),s
        ports[s]=dict(rows=physical['rows'],input_sha=h.hexdigest())
    finish('hybrid',dict(cohorts=parts,ports=ports,total_rows=total,
           scope='Reversible word schedule starting with 70 moments. Only four raw jet values and 31 converted positions are supplied to its inverse.'),
           dict(build=False,new_score=None,net_saving=None,exact_T=None,exact_Q=None,HMR=None,
                missing=['physical frame, gates, routing and controls','coherent odd jumps in synthesis','global circuit and verification']))
if __name__=='__main__':main()
