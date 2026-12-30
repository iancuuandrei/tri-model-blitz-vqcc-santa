# SPDX-License-Identifier: Apache-2.0
"""Regenerate all control and commuting-order evidence directly from raw FCIDUMP."""
from controls93 import *
def main():
    checkenv()
    assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
    inputs=ref.load_reference(ref.check_fcidump()),ref.load_fixed_shifts()
    controls=json.loads((HERE/'controls.json').read_text())
    out={}
    for tag,rec in controls.items():
        fresh=table(HERE/rec['path'],inputs)
        assert fresh['official']==rec['official'] and fresh['sha256']==rec['sha256']
        out[tag]=fresh
    for root in ('prep','hybrids'):
        for f in (HERE/root).glob('*/reorder.cpu.json'):
            rec=json.loads(f.read_text())
            fresh=table(HERE/rec['path'],inputs)
            assert fresh['official']==rec['official'] and fresh['sha256']==rec['sha256'] and fresh['passes']
            out[f.parent.name]=fresh
    proof=HERE.parent/'chem_astra89_certify_v7apex_267m_allgreen/verify_logs'
    v=json.loads((proof/'summary.json').read_text())
    assert v['status']=='PASS' and len(set(t['salt'] for t in v['rounds']))==3
    assert all(t['score']==v['score'] and t['exit_code']==0 and t['status']=='PASS' and t['verified_shots']==94272 and
               digest(proof/('verify_'+t['tag']+'.json'))==t['json_sha256'] for t in v['rounds'])
    assert v['verified_shots_total']==282816 and v['ccx_per_pass']==3817
    cert=dict(status='CERTIFIED',origin='#89 inherited',salts=3,shots=v['verified_shots_total'],score=v['score'],
              pass_ccx=v['ccx_per_pass'],summary=str(proof/'summary.json'),summary_sha256=digest(proof/'summary.json'),
              submission_npz_sha256=v['sha256']['submission_npz'])
    cache=HERE.parent/'chem_v4_council/council_01/chair/femoco_ref_cache.npz'
    with np.load(cache) as z:
        assert str(z['fcidump_sha256'])==PINS['FCIDUMP']
        for k in ['H1_I','Hsym_lower']:assert np.array_equal(inputs[1][k],z[k])
    savejson(HERE/'raw_controls.json',dict(records=out,reference_reparsed=True,exact_matches=len(out),certified=cert,
        council_cache_sha256=digest(cache),input_hashes=PINS,process=cpu_info()))
    print('raw controls exactly reproduced',len(out),cpu_info())
if __name__=='__main__':main()
