# SPDX-License-Identifier: Apache-2.0
"""Shared R26 880-qubit scan with the 408 outstanding diagonal HMR records."""
from woven_diagonal import *
from three_scan import fixture_set,dense_opening
def run(solver=together,cap=880,name='combined_scan'):
    q='--fast' in sys.argv
    geometry(cap-863)
    x,y,raw,oracle,support=fixture_set(q)
    if not q:
        prev=read25('opposite')['weighted']
        assert sha(x[:102400])==prev['input_sha'] and sha(y[:102400])==prev['output_sha'] and support==prev['support_sha']
    before,opening=dense_opening(oracle,raw)
    r=all_path(x,y,oracle,int(oracle[1].sum()),cap,solver)
    phase=before^r.pop('phase_bits')
    assert phase and phase.bit_count()<len(x)
    opening.update(combined_phase_sha=hashlib.sha256(phase.to_bytes((len(x)+7)//8,'little')).hexdigest(),
                  combined_phase_ones=phase.bit_count())
    assert r['peak_Q']==cap
    assert r['total_T']==r['forward_T']+r['return_T']+r['scan_T']
    if not q:
        prev=read25('three_scan')
        assert opening==prev['opening']
        for field in ('input_sha','output_sha','mask_sha','phase_sha','support_sha','selector_lane_pairs','root_incidents','total_incidences'):
            assert r[field]==prev['physical'][field],field
    assert r['pending_at_entry']==408
    finish(name,dict(physical=r,opening=opening,weighted_support=support,raw_sha=sha(raw),extra_rows=1337,
                 weighted=len(x)-1337,extra_series_checks=70*1337,independent_triples=5),
           missing=['Raw preparation of DP and larger jumps, complete verification and build.'])


if __name__=='__main__':run()
