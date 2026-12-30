# SPDX-License-Identifier: Apache-2.0
"""Validate costs from the actual simulated operations, both representations
of the input, dense bit masks, the previous reference and independent replays.
"""
from geometry import *
from math import isclose
programs='geometry tight linked weighted'.split()
def cost(r,n):
    assert r['rows']==n and r['failed_values']==r['failed_phases']==r['unclean_scratch']==0
    assert 852<=r['peak_Q']<=939
    masks=0;t=0
    for p in ('forward','return','scan'):
        if p+'_ops' not in r:continue
        op=r[p+'_ops']
        assert op.get('CCX',0)+op.get('CCZ',0)==r[p+'_T']
        assert op.get('HMR',0)==r['HMR_'+p if p!='scan' else 'scan_masks']
        masks+=op.get('HMR',0);t+=r[p+'_T']
    assert masks*n==r['sign_lane_pairs']
    if 'parts' in r:assert sum(r['parts'].values())==t==r['total_T']
    return t

def collect():
    check7()
    cert=read(ROOT10/'RESULTS.json')['CERTIFIED']
    gate=rec8('handoff_budget')['PROJECTED']
    files={k:ROOT18/'receipts'/(k+'.json') for k in programs}
    docs={k:read(f) for k,f in files.items()}
    for doc in docs.values():
        p=doc['PROJECTED']
        assert p['build'] is False and p['net_saving'] is None and p['new_score'] is None
    d={k:doc['VERIFIED'] for k,doc in docs.items()}
    assert cert['official_score']==306231705417.759 and cert['Q']==889
    assert cert['official_shots']==307200 and cert['phase_errors']==cert['value_errors']==0
    assert set(programs)=={q.stem for q in (ROOT18/'receipts').glob('*.json')}
    old=read(R15/'RESULTS.json')
    assert old['CERTIFIED']==cert and old['replayed']['neon_twostep']['replayed']
    h=d['geometry']['trajectory']
    assert h==d['tight']['paths']
    assert h['witnesses']==4181 and h['without_stop']==1597 and h['failures']==0
    assert h['verified_following_recovery']==15494
    fib=[0,1]
    for _ in range(17):fib.append(fib[-1]+fib[-2])
    for m in range(18):assert h['all_terminal_counts'][str(m)]==fib[max(17-m,1)]
    assert sum(h['all_terminal_counts'].values())==4181
    assert h['bit_count_schedule_only']==11 and h['bit_count_with_stop']==13
    ref=read(R15/'receipts'/'two_words.json')['VERIFIED']
    for k,n,b in [('all_histories',4181,d['geometry']),('directed',3325,ref['directed_gates']),
                    ('reference',103078,ref['reference_gates'])]:
        r=d['tight'][k]
        assert cost(r,n)==172376 and r['peak_Q']==889
        assert r['stop_bits_at_phase']==4 and r['pending_at_phase']==1632
        for key in ('input_sha','output_sha'):assert r[key]==b[key]
        for direction in ('forward','return'):
            assert r[direction+'_T']==sum(r[direction+'_ledger'].values())
            assert r[direction+'_ledger']==d['tight']['reference'][direction+'_ledger']
    a=d['tight']['reference']
    savings=d['tight']['removed_vs_two_words_T']
    assert savings==2848
    for direction in ('forward','return'):
        p=ref['reference_gates'][direction+'_ledger'];t=a[direction+'_ledger']
        dif={k:p[k]-v for k,v in t.items() if p[k]!=v}
        assert dif==dict(precode=982,detect=-26,routing=1176,history=-708)
        assert sum(dif.values())==1424
    paths={}
    for tag,n,num,key in [('linked',2768,86918,'joint_narrow'),('weighted',102400,3178965,'narrow_weighted')]:
        v=d[tag];r=v['physical'];bh=read(R15/'receipts'/(key+'.json'))['VERIFIED']['physical']
        assert cost(r,n)==309791 and r['peak_Q']==889 and r['scan_T']==45045 and r['root_incidents']==num
        assert r['pending_at_entry']==2688 and v['retained_stop_bits']==4
        assert r['nonzero_points']==4095 and r['selector_lane_pairs']==4095*n
        assert r['payload_basis_lane_pairs']==4095*n*12
        assert r['failed_payload_coefficients']==r['failed_selectors']==0
        assert r['parts']['common']==a['forward_T']==85540 and r['parts']['undo_common']==a['return_T']==86836
        for field in ('input_sha','output_sha','mask_sha','phase_sha','phase_negative','support_sha','scan_ops'):
            assert r[field]==bh[field],(tag,field)
        assert bh['total_T']-r['total_T']==savings
        for field,val in r['parts'].items():
            if field not in ('common','undo_common'):assert val==bh['parts'][field]
        paths[tag]={key:val for key,val in r.items() if not key.endswith('_ops')}
    budgets={}
    for k in ('300','290','285','280','275'):
        maximum=gate['limits'][k]['limit_exclusive']
        assert isclose(maximum,cert['charged_T']*int(k)*1e9/cert['official_score'],rel_tol=1e-12)
        budgets[k]=dict(exclusive_mean_T=maximum,Q=889,measured_segment_T=309791,available_for_all_missing_T=maximum-309791)
    return dict(schema='free_width_arch_18/1',CERTIFIED=cert,
              VERIFIED=dict(geometry=h,cores=d['tight'],continuous=paths,removed_vs_R15_narrow_T=savings,
                       receipts={k:digest(f) for k,f in files.items()}),
              PROJECTED=dict(budgets=budgets,
                 scope='Width held globally, reference zero-error factor, 4 raw jets and 31 supplied later digits.',
                 missing=['physical preparation of the mixed input and coherent jumps','contest control, classical bits, full cost, global correctness and qualification'],
                 new_score=None,net_saving=None,full_T=None,full_Q=None,build=False,official_run=False,upload=False),
             replayed={})
if __name__=='__main__':
    dest=ROOT18/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['VERIFIED']['receipts']),'programs,',len(doc['replayed']),'member replays',flush=True)
    print(doc['PROJECTED']['budgets']['285'],flush=True)
