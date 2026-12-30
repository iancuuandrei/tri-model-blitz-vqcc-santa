# SPDX-License-Identifier: Apache-2.0
"""Run only with python -I -B guard.py s1/run.py from tandem_39_40."""
import json, random
from isolated import Gates, F, g24, ft, tw, s1, base, digests, raw, root, sha
from pathlib import Path
from trace_pair import check_tensor, reference, measured_phase, parity, bitview

def challenge(k,kind,dirty,seed,drop=False,N=512):
    b=Gates(N,seed)
    r=random.Random(seed^1321777)
    def draw(n):return [r.getrandbits(n) for _ in range(N)]
    def reg(w,nums,cl=False):
        a=b.alloc_bits(w) if cl else b.alloc_qubits(w)
        b.put(a,nums)
        return a
    us=draw(24)
    edge=[0,1,4095,4096,4097,0xffffff,8192,0x800000]
    us[:len(edge)*4]=edge*4
    us[32:64]=range(32)
    u=reg(24,us)
    by=draw(12);by[:16]=[0,4095]*8
    borrowed=reg(12,by)
    pairs=[]
    for j in range(k):
        ws,ms=draw(24),draw(24)
        ms[8:16]=[0]*8
        ws[16:24]=[0]*8
        ms[24:32]=[0xffffff]*8
        ms[32:56]=[1<<i for i in range(24)]
        pairs.append((reg(24,ws),reg(24,ms,True)))
    cc,ss=draw(24),draw(12)
    if kind=='scalar':cc=[0]*N
    if kind=='constant':ss=[0]*N
    cc[12:16]=ss[12:16]=[0]*4
    constant=reg(24,cc,True) if kind!='scalar' else None
    scalar=reg(12,ss,True) if kind!='constant' else None
    init=b.num_allocated_qubits
    before={v:v.v for v in b.live|b.classical}
    expected=[reference(q,ps,c,s) for q,ps,c,s in zip(us,zip(*[zip(b.data(w),b.data(m)) for w,m in pairs]),cc,ss)]
    snapshot=measured_phase(b,u,pairs,constant,scalar,borrow=borrowed if dirty else None,drop=drop)
    assert b.num_allocated_qubits==init
    assert b.live|b.classical==set(before)
    assert all(v.v==x for v,x in before.items())
    dencheck=[g24.mul24(q,q^(q>>12)) for q in us]
    assert all(d<4096 for d in dencheck)
    assert snapshot[0]==tuple(sum(((n>>j)&1)<<i for i,n in enumerate(dencheck)) for j in range(12))
    fail=(b.phase^sum(x<<i for i,x in enumerate(expected))).bit_count()
    assert bool(fail)==drop
    assert b.T==(99+76+84+(0 if drop else 76) if dirty else 99+59)
    assert b.peak-init==(24 if dirty else 45)
    return dict(words=k,mask=kind,dirty=dirty,drop=drop,shots=N,seed=seed,peak_extra=b.peak-init,T=b.T,
                HMR=b.hmr_count,phase_errors=fail,source_masks_or_scratch_errors=0)

def main():
    variants=[(2,'constant'),(4,'constant'),(2,'scalar'),(4,'both')]
    tests=[challenge(k,kind,dirty,0x617600+j+10*seed) for seed in range(2) for j,(k,kind) in enumerate(variants) for dirty in (False,True)]
    neg=[challenge(4,'both',dirty,0xb00b,True) for dirty in (False,True)]
    for name in ['kernel19','phase17_component','phase6','retire_child','phase_lift','half_search','narrow19','neon_kernels','return_pass','sites','chart63','extract_factor_order','stack/code/confluent_ext','stack/fixed_input/runs/20261119T020200Z-return-payments/carry_flip','r2_early','polarized_gf16_kernels']:
        raw(name)
    census=root.parent/'meta_flip_37/results/expanded_census.json'
    digests['../meta_flip_37/results/expanded_census.json']=sha(census.read_bytes())
    cc=json.loads(census.read_text())['VERIFIED']
    assert cc['aligned']==360 and cc['endpoints']==20 and cc['jb']==20 and cc['short']==4
    assert cc['source_sha256']['polarized_gf16_kernels.py']==digests['polarized_gf16_kernels.py']
    ans=dict(tensor=check_tensor(),tests=tests,negative=neg,source_sha256=digests)
    print('VERIFIED isolated',ans['tensor'],sum(t['shots'] for t in tests),'schedule-shots',sum(t['phase_errors'] for t in tests),'phase errors')
    for t in tests[:2]+neg:print(t)
    Path('tests.json').write_text(json.dumps(ans,indent=2)+'\n')
if __name__=='__main__':main()

