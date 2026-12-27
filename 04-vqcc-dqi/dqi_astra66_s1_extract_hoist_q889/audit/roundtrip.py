# SPDX-License-Identifier: Apache-2.0
"""S1 boundary round trip. Supply the actual prefix flag and synthetic zero-debts at the external terminal seam."""
from physical import *
from runner import tail,ce,ext,W,Builder
import parent55,hoist5,sys,time,os,hashlib
def run(n,edge,tag,seed):
    t0=time.monotonic()
    b=Builder(n,seed+57)
    sy=syndromes(n,seed,edge)
    raw=geometry(sy);del sy
    heads=[b.alloc_qubits(24) for i in range(35)]
    for h,z in zip(heads,raw):put(h,z)
    words,bad=first_two(raw)
    expected=oracle(words,4)
    ext._pa_raw=(heads[33][:12],heads[33][12:])
    old=ext.hmr_flag
    seen=[]
    def record(w):
        seen.append(w.v)
        return old(w)
    ext.hmr_flag=record
    def stage(name):
        print(name,b.T,'s',round(time.monotonic()-t0,1),'scratch',b.errors.bit_count(),flush=True)
        if name=='confluent_prefix_node_02':
            for j in range(5):assert not np.any((get(heads[j],n)!=words[j])&~bad),j
        if name=='confluent_prefix_node_03':
            for j in range(7,35):assert not np.any((get(heads[j],n)!=expected[j])&~bad),j
    rec=ext.prefix(b,heads[:33],None,stage=stage)
    assert len(seen)==8
    carry=rec['_wide_carry']
    def digest_heads():
        h=hashlib.sha256()
        for w in heads:
            for a in w:h.update(a.v.to_bytes((n+7)//8,'little'))
        return h.hexdigest()
    prefix_hash=digest_heads()
    gauge=tail.gauge_prefix(b,carry);f=b.T;cf=b.charged
    tail.gauge_return(b,carry,gauge)
    E=b.alloc_qubits(1)[0];E.v=seen[-1]
    ext.pay(rec.pop('mE31'),E)
    def zero_mask(w):
        v=b.full
        for a in w:v&=~a.v
        bit=b.alloc_bits(1);bit[0].v=b.rng.getrandbits(n)
        b.phase^=v&bit[0].v
        return bit
    rec['E']=E;rec['mz']=zero_mask(heads[32])
    rec['rz']={s:zero_mask(heads[s]) for s in range(16,31,2)}
    start=b.T;cr=b.charged
    ext.closing(b,heads[:33],carry,rec,stage=stage)
    assert not b.cb and not b.stack and b.num_allocated_qubits==840
    value=np.zeros(n,dtype=bool)
    for h,z in zip(heads,raw):value|=get(h,n)!=z
    as_array=lambda v:np.unpackbits(np.frombuffer(v.to_bytes((n+7)//8,'little'),np.uint8),bitorder='little')[:n].astype(bool)
    scratch=as_array(b.errors);phase=as_array(b.phase)
    def scores(group):return dict(count=int(group.sum()),value=int((value&group).sum()),scratch=int((scratch&group).sum()),phase=int((phase&group).sum()))
    result=dict(prefix_sha256=prefix_hash,restored_sha256=digest_heads(),
        prefix_charged_T=cf/n,return_charged_T=(b.charged-cr)/n,
        phase_errors_correct_values=int((phase&~value).sum()),phase_lanes=np.flatnonzero(phase).tolist()[:512],tag=tag,n=n,seed=seed,mask_seed=seed+57,edge=edge,peak=b.peak,forward=f,reverse=b.T-start,
        regular=scores(~bad),singular=scores(bad),failure_lanes=np.flatnonzero(value|scratch|phase).tolist()[:512],
        peak_rss_decimal_MB=__import__("logic").peak_mb(),wall_seconds=round(time.monotonic()-t0,2))
    print(result,flush=True)
    (W/('roundtrip_'+tag+'_'+str(n)+'.json')).write_text(json.dumps(result,indent=2))
    assert not ((value|scratch|phase)&~bad).any()
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],668895)
