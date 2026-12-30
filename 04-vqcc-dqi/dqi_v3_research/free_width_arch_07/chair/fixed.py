# SPDX-License-Identifier: Apache-2.0
"""All 71 words under a supplied common control. H intermediate frames
are *checks* only and are unavailable to every routine in sweep9.py."""
from local7 import *
import sweep9 as r
from rows35 import wire_layout,make,clear,pa,pack,equal
from hwalk import encodeH
C=852
def refs(src):
    n=len(src)
    z=np.ones((n,71),np.uint16);z[:,1:]=src[:,:70]
    hit=src[:,70]>=9
    _,steps=wire_layout()
    # Sparse checkpoints keep every program under the process memory cap.
    refs={}
    for b in (7,9):
        for i in range(1,b+1):
            t=np.zeros((n,2*b+2),np.uint16)
            t[:,:-1]=z[:,:2*b+1];refs[b,i]=t
    for pos,u in pieces(src,4096):
        sub=np.flatnonzero(u[70]>=9)
        if not len(sub):continue
        w=u[:,sub];at=pos+sub
        d=homogeneous(len(sub));q=d[:0];e=w[:18]
        for i in range(1,10):
            d,q,e=ag.forward(d,q,e,1)
            h=encodeH(d,q,e) if len(e) else d[:0]
            dr,qr,hr=steps[i]
            for b in (7,9):
                if i>b:continue
                k=2*(b-i)
                ids=[a[0]//12 for a in dr+qr+hr[:k]]+[2*b+1]
                refs[b,i][np.ix_(at,ids)]=np.vstack((d,q,h[:k],I[d[0]])).T
    return z,hit,refs

def test(frames,mode,sweep=r,probe_all=True,continuation=None):
    z,hit,ref=frames;words,steps=wire_layout()
    n=len(z);active=hit.astype(np.uint16)
    ctrl=int.from_bytes(np.packbits(active,bitorder='little').tobytes(),'little')
    def target(b):
        t=z.copy();t[:,:2*b+1]=ref[b,b][:,:-1]
        return t
    raw=mode=='prefix'
    source=z if raw else target(7)
    out=target(9)
    s=pa.g.ExactGateSim(pack(source.T)+[ctrl],n,36,853);before=s.v.copy()
    checks=0
    def compare(b,i,t):
        nonlocal checks
        assert s.live==865 and not s.hmr_targets and not s.hmr_paid
        assert s.phase==phase and all(not s.v[a] for a in s.spare)
        stop=2*b+1
        try:equal(s,words[:stop]+[t],ref[b,i].T)
        except AssertionError:
            actual=[s.v[j] for reg in words[:stop]+[t] for j in reg]
            print('DIFF',b,i,sorted({a//12 for a,(x,y) in enumerate(zip(actual,pack(ref[b,i].T))) if x!=y}),flush=True)
            raise
        assert s.v[12*stop:853]==before[12*stop:853]
        checks+=1
    def run(t,back):
        stamps={}
        def passage(t,b,reverse,start):
            for m in (range(b-1,start-1,-1) if reverse else range(start,b)):
                if reverse and probe_all:compare(b,m+1,t)
                tick=s.t_count()
                t=sweep.advance(s,steps,m,t,reverse,b)
                stamps['%d.%d'%(b,m)]=s.t_count()-tick
                if not reverse and probe_all:compare(b,m+1,t)
            return t
        if raw:return passage(t,9,back,0),stamps
        # The two walks meet above the leaf. The low 14-moment vector
        # does not appear in the algorithm, even transiently.
        b1,b2=(9,7) if back else (7,9)
        t=passage(t,b1,True,1)
        if probe_all:compare(b1,1,t)
        tick=s.t_count()
        sweep.taps(s,steps,t)
        stamps['bridge']=s.t_count()-tick
        if probe_all:compare(b2,1,t)
        t=passage(t,b2,False,1)
        return t,stamps
    phase=0
    p=None if raw else make(s,steps[7][0][0])
    setup=s.t_count()
    if not raw:compare(7,7,p)
    t,f=run(p,False)
    equal(s,words,out.T);compare(9,9,t)
    if raw:clear(s,steps[9][0][0],t);s.check_clean()
    fw=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    if continuation is not None:
        assert raw
        continuation(s,words)
        equal(s,words,out.T);s.check_clean()
        assert s.v[C]==ctrl and s.phase==0 and s.ops==ops
    phase=ag.phase_probe(s,853);after=s.ops.copy()
    if raw:t=make(s,steps[9][0][0])
    p,bw=run(t,True)
    if not raw:compare(7,7,p);clear(s,steps[7][0][0],p)
    rev=s.t_count()-fw
    measurement=ag.measurement(s,before,phase,ops,mid,n,fw,rev,after)
    assert fw==sum(f.values())+(39 if raw else 69)
    assert rev==sum(bw.values())+(69 if raw else 39)
    measurement.update(input_sha=sha(source),output_sha=sha(out),control_sha=sha(active),
        active=pop(hit),off=pop(~hit),rows_fwd=f,rows_rev=bw,checkpoints=checks,
        inside_fwd=fw-setup,inside_rev=rev-(0 if raw else 39),
        counted_both_T=fw+rev-(0 if raw else 108),
        cohorts={k:pop(hit[sl]) for k,sl in COHORTS.items() if k!='all'})
    print('VERIFIED',mode,n,pop(hit),fw-setup,rev-(0 if raw else 39),measurement['counted_both_T'],measurement['sign_lane_pairs'],s.peak,f,bw,flush=True)
    return measurement

def main():
    check6()
    src=data6();fast='--fast' in sys.argv
    if fast:src=src[-1090:]
    frames=refs(src)
    a=test(frames,'prefix')
    b=test(frames,'fixed')
    assert a['output_sha']==b['output_sha']
    if fast:return
    site=rec6('recent')['VERIFIED']['sites']['7']
    assert site['rows_E']['output_hash']==b['output_sha']
    assert b['control_sha']==a['control_sha']==site['control_sha']
    assert a['output_sha']==rec6('ladder')['VERIFIED']['prefix_9']['output_sha']
    done7('fixed',dict(prefix=a,fixed=b,scope='Two controlled exact subcircuits. Fixed = supplied live A,B,T to D,Q. Prefix = starts from (1,S). Both use level>=9. No paid controls or skip routing.'),
        dict(full_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
