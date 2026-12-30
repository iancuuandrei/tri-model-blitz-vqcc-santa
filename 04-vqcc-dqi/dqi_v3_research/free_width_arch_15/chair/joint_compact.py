# SPDX-License-Identifier: Apache-2.0
"""Repeat the regression through the compact core, in a single simulation."""
from compact import *
def compare(a,b):
    for k in ('rows','input_sha','output_sha','mask_sha','support_sha','selector_lane_pairs','payload_basis_lane_pairs','phase_negative','phase_sha','scan_T','scan_ops','root_incidents'):
        assert a[k]==b[k],k
    for k,t in a['parts'].items():
        if k not in ('common','undo_common'):assert t==b['parts'][k]
def validate(r):
    assert r['parts']['common']==86034 and r['parts']['undo_common']==87330
    assert r['peak_Q']==917 and r['total_T']==310779
def regression15(quick):
    d=joint(compact,917,quick);r=d['physical'];validate(r)
    if quick:return
    control=read(ROOT15/'receipts'/'regression.json')['VERIFIED']
    for k in ('core_input_sha','core_output_sha','cases'):assert d[k]==control[k]
    compare(r,control['physical'])
    finish15('joint_compact',d)

def weighted15(quick):
    data,x=assemble(quick);want=np.hstack((data[:,70:106],data[:,141:176]))
    oracle=reference(quick);n=oracle[2];roots=int(oracle[1].sum())
    assert len(x)==n+544
    print('PORT weighted',n,roots,flush=True)
    ans=program(x[-n:],want[-n:],oracle,roots,True,scanner=dense_twisted,source=combined,
                sink=back,cap=917,solver=compact)
    validate(ans)
    if quick:return
    control=read(R14/'receipts'/'joint_four_dense.json')['VERIFIED']['physical']
    compare(ans,control)
    assert ans['rows']==102400 and ans['failed_payload_coefficients']==ans['failed_selectors']==0
    assert ans['failed_values']==ans['failed_phases']==ans['unclean_scratch']==0
    finish15('joint_weighted',dict(physical=ans,
       scope='Same four raw coefficients and 31 supplied later digits as R14. Dense nonzero-point scan, bit masks, inverse and HMR signs. Compressed exceptional pivot handling.'))

if __name__=='__main__':
    check7()
    (weighted15 if '--weighted' in sys.argv else regression15)('--fast' in sys.argv)
