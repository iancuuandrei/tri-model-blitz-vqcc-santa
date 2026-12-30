# SPDX-License-Identifier: Apache-2.0
"""Validate costs from the actual simulated operations, both representations
of the input, dense bit masks, the previous reference and independent replays.
"""
from crossing import *
from math import isclose
programs='crossing thresholds controls adjoint linked weighted'.split()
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
    files={k:ROOT20/'receipts'/(k+'.json') for k in programs}
    docs={k:read(f) for k,f in files.items()}
    for doc in docs.values():
        p=doc['PROJECTED']
        assert p['build'] is False and p['net_saving'] is None and p['new_score'] is None
    d={k:doc['VERIFIED'] for k,doc in docs.items()}
    assert cert['official_score']==306231705417.759 and cert['Q']==889
    assert cert['official_shots']==307200 and cert['phase_errors']==cert['value_errors']==0
    assert set(programs)=={q.stem for q in (ROOT20/'receipts').glob('*.json')}
    archive=read(R15/'RESULTS.json')
    assert archive['CERTIFIED']==cert and archive['replayed']['neon_transport']['replayed']
    old=read(R18/'RESULTS.json')
    assert old['CERTIFIED']==cert
    h=old['VERIFIED']['geometry']
    assert h['witnesses']==4181 and h['verified_following_recovery']==15494
    prior=old['VERIFIED']['cores']
    model=prior['reference']
    assert cost(model,103078)==172376
    trail={}
    for tag,total in zip(programs[:4],(169928,167364,160036,157980),strict=True):
        v=d[tag];a=v['reference']
        assert v['removed_vs_R18_T']==172376-total
        for key,n in [('all_histories',4181),('directed',3325),('reference',103078)]:
            r=v[key]
            assert cost(r,n)==total and r['peak_Q']==889
            assert r['stop_bits_at_phase']==4 and r['pending_at_phase']==1632
            for field in ('input_sha','output_sha'):assert r[field]==prior[key][field]
            for direction in ('forward','return'):
                assert r[direction+'_T']==sum(r[direction+'_ledger'].values())
                for suffix in ('_ledger','_ops','_T'):
                    assert r[direction+suffix]==a[direction+suffix]
        changes={}
        for p in ('forward','return'):
            changes[p]=model[p+'_T']-a[p+'_T']
            assert changes[p]>0
        assert changes['forward']==changes['return']
        trail[tag]=dict(peak_Q=889,T=total,step_T=sum(changes.values()),differences_T=changes,
                        receipt=tag+'.json',forward=a['forward_ledger'],back=a['return_ledger'])
        model=a
    savings=sum(x['step_T'] for x in trail.values())
    assert savings==14396==172376-cost(a,103078)
    t=d['thresholds']['decoder']
    assert len(t)==16 and max(r['scratch'] for r in t)==10
    assert all(r['signs']==r['T']*16 for r in t)
    z=d['adjoint']['basis']
    assert len(z)==16 and sum(r['rows'] for r in z)==732672
    assert sum(r['ref']['T']-r['current']['T'] for r in z)==1028
    assert max(r['current']['Q'] for r in z)<=889
    assert trail['adjoint']['step_T']==2056
    paths={}
    for tag,n,num,key in [('linked',2768,86918,'joint_narrow'),('weighted',102400,3178965,'narrow_weighted')]:
        v=d[tag];r=v['physical'];bh=read(R18/'receipts'/(tag+'.json'))['VERIFIED']['physical']
        assert cost(r,n)==295395 and r['peak_Q']==889 and r['scan_T']==45045 and r['root_incidents']==num
        assert r['pending_at_entry']==2688 and v['retained_stop_bits']==4
        assert r['nonzero_points']==4095 and r['selector_lane_pairs']==4095*n
        assert r['payload_basis_lane_pairs']==4095*n*12
        assert r['failed_payload_coefficients']==r['failed_selectors']==0
        assert r['parts']['common']==a['forward_T']==78342 and r['parts']['undo_common']==a['return_T']==79638
        assert bh['total_T']==309791 and r['parts']['common']+r['parts']['undo_common']==157980
        assert r['total_T']-157980==137415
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
        budgets[k]=dict(exclusive_mean_T=maximum,Q=889,measured_segment_T=295395,available_for_all_missing_T=maximum-295395)
    return dict(schema='free_width_arch_20/1',CERTIFIED=cert,
              VERIFIED=dict(cores=trail,continuous=paths,removed_vs_R18_T=savings,
                       verified_controls=256,bilinear_rows=732672,upstream_history_cases=4181,
                       neon=archive['replayed']['neon_transport'],
                       receipts={k:digest(f) for k,f in files.items()}),
              PROJECTED=dict(budgets=budgets,
                 scope='Width held globally, reference zero-error factor, 4 raw jets and 31 supplied later digits.',
                 missing=['physical preparation of the mixed input and coherent jumps','contest control, classical bits, full cost, global correctness and qualification'],
                 new_score=None,net_saving=None,full_T=None,full_Q=None,build=False,official_run=False,upload=False),
             replayed={})
if __name__=='__main__':
    dest=ROOT20/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['VERIFIED']['receipts']),'programs,',len(doc['replayed']),'member replays',flush=True)
    print(doc['PROJECTED']['budgets']['285'],flush=True)
