# SPDX-License-Identifier: Apache-2.0
"""Reduced algebraic fixtures. No claim about the chemistry of a truncated array."""
from local154 import *
m,engine=init()
np=m.np
q,e,w,hi=m.load_state(root/'chem_v10_a100_overnight/job04c_winners/11_127_35/candidate.npz')
# Shape-only test using small fixtures coupled to the same physical raw integrals.
raw=m.ref.load_reference(m.ref.check_fcidump())
meta=dict(shapes={},sources=m.SOURCES)
assert m.SOURCES[:4]==('V10_job04da2_b79_superorbital_sub225m','V10_job04db_strict_fp32_sub243m_push',
 'V10_job04db_strict_fp32_sub243m','V10_job04e_prefix_relax_l12_sub235m')
for b in (79,87,95,111,127):
 st=q[:76+b],e,w[:1,:b,:3],hi[:1,:3]
 info=m.stiffpack(st,raw)
 packed=m.apply_packing(st,info)
 assert info['max_diff']==0 and info['packed_tail']<=info['original_tail']+1e-10
 assert np.array_equal(m.decode(st[0],st[1]),m.decode(packed[0],packed[1]))
 meta['shapes'][str(b)]=dict(original_tail=info['original_tail'],packed_tail=info['packed_tail'],max_diff=info['max_diff'])
 print(b,peak(),meta['shapes'][str(b)])
# Independent brute force for the binary bank XOR row objective. Include final partial banks.
costs=[]
for n in (16,17,31,79,1473):
 x=np.random.default_rng(n).random((n,2))
 ofs=m.offset_fit(x)
 total=x[np.arange(n),ofs].sum()
 best=float('inf')
 for start in range(0,32768,1024):
    p=((np.arange(start,start+1024)[:,None]>>np.arange(16))&1)
    bill=np.zeros(len(p))
    for j in range(0,n,16):
        t=x[j:j+16]
        cols=np.arange(len(t))
        bill+=np.minimum(t[cols,p[:,:len(t)]].sum(1),t[cols,1-p[:,:len(t)]].sum(1))
    best=min(best,float(bill.min()))
 assert abs(total-best)<1.e-10
 costs.append(dict(n=n,best=best,got=float(total)))
# A tie must retain source order. A noncommuting permutation must fail.
identity=np.arange(75)
st=q,e,w,hi
assert m.apply_packing(st,dict(order_new_to_old=identity,selected='original',bit_identical=True,max_diff=0)) is st
identity[[0,1]]=identity[[1,0]]
try:m.commute(st,identity)
except Exception as exc:assert 'noncommuting order' in str(exc)
else:raise AssertionError('unsafe order accepted')
assert 'torch' not in sys.modules and peak()<240000000
meta.update(status='PASS',binary_minima=costs,rejected_illegal_order=True,peak_rss_bytes=peak(),script_sha256=m.sha(v2))
m.write_json(here/'shapes.json',meta)

