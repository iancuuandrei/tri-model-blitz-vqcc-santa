# SPDX-License-Identifier: Apache-2.0
"""Validate a completed snapshot without touching unqualified outputs."""
from unified import *
from math import isclose
names='unified packed mirror70 mirror_gates lookahead stieltjes transfer parity fixed13 defer13 double35 paired_gates carry35 entry35 bridge35 rot35 direct35 idle35 terminal35 terminal_sweep frame35 dual35 dual_frame35'.split()
def collect():
    check7()
    cert=read(HERE8/'RESULTS.json')['CERTIFIED']
    gate=rec8('handoff_budget')['PROJECTED']
    files={name:R9/'receipts'/(name+'.json') for name in names}
    docs={name:read(path) for name,path in files.items() if path.exists()}
    for doc in docs.values():
        assert doc['PROJECTED']['build'] is False and doc['PROJECTED']['net_saving'] is None
        assert doc['PROJECTED'].get('new_score') is None
    d={k:v['VERIFIED'] for k,v in docs.items()}
    for name in names:assert name in d,name
    assert cert['official_score']==306231705417.759 and cert['Q']==889
    assert cert['official_shots']==307200 and cert['phase_errors']==cert['value_errors']==0
    assert gate['unchanged_Chien_mean']==43965.04040690104
    assert d['packed']['projection_T']==12480 and d['packed']['signs']==273362856
    assert d['packed']['local_peak_Q']==888
    assert docs['packed']['PROJECTED']['named_gate_subtotal_T']==120024
    cohorts={'historical':14,'directed':664,'weighted':102400}
    conditions={}
    for c,count in cohorts.items():
        def row(n):return d[n]['cohorts'][c]
        def fp(n):return row(n)['hashes']
        for n in ('stieltjes','lookahead','transfer','parity','double35'):
            assert row(n)['rows']==count and row(n)['failed']==0
        assert fp('stieltjes')['normalized_terminal']==fp('lookahead')['normalized_terminal']==row('mirror70')['normalized_terminal']==fp('double35')['normalized_terminal']
        assert fp('transfer')['moments']==fp('parity')['moments']==fp('double35')['moments']==fp('stieltjes')['moments']==rec8('jump2')['VERIFIED']['cohorts'][c]['hashes']['raw_S']
        assert fp('transfer')['raw_quotients']==fp('parity')['raw_quotients']==fp('stieltjes')['raw_quotients']
        assert fp('transfer')['degree']==fp('parity')['degree']==fp('lookahead')['support']
        assert row('fixed13')==row('defer13')
        assert row('paired_gates')==row('carry35')
        assert row('entry35')['linked']==row('carry35')['passed']==row('double35')['supported']
        assert fp('entry35')['boundary']==fp('carry35')['boundary']==fp('double35')['boundary']
        if 'bridge35' in d:
            assert fp('bridge35')['boundary']==fp('entry35')['boundary']
            assert fp('bridge35')['unpacked']==fp('entry35')['unpacked']
        if 'rot35' in d:
            assert fp('rot35')['supported_tape']==fp('carry35')['supported_tape']
            if 'direct35' in d:assert fp('direct35')['supported_reversal']==fp('rot35')['supported_reversal']
        if 'idle35' in d and 'direct35' in d:
            assert fp('idle35')['true_DP']==fp('direct35')['terminal_DP']
        assert fp('idle35')['padded_DP']==fp('terminal35')['padded_DP']
        assert fp('terminal35')['normalized_terminal']==fp('double35')['normalized_terminal']
        assert fp('terminal35')['all_D_K']==fp('dual35')['all_D_K']
        assert row('terminal35')['failed']==row('dual35')['failed']==0
        conditions[c]=dict(rows=count,nonordinary_inputs=row('lookahead')['stats']['handled_irregular'],
            odd_jump3=row('stieltjes')['stats'].get('block_3',0),
            fixed13_linked=row('fixed13')['eligible'],paired_jump2_linked=row('carry35')['jump2'],
            paired_linked=row('carry35')['passed'],paired_excluded=row('carry35')['excluded'],
            output_sha=fp('double35')['normalized_terminal'],moments_sha=fp('stieltjes')['moments'])
    assert conditions['weighted']['paired_jump2_linked']==731 and conditions['weighted']['odd_jump3']==1489
    assert conditions['directed']['paired_excluded']==609
    measurements={}
    for name in ('fixed13','defer13','paired_gates','carry35','entry35','bridge35','rot35','direct35','idle35'):
        if name not in d:continue
        row=d[name]['physical']
        for record in [row]+([d[name]['synthetic']] if 'synthetic' in d[name] else []):
            assert record['peak_Q']<=889
            assert not (record['failed_phases'] or record['failed_values'] or record['unclean_scratch'])
            assert (record['HMR_forward']+record['HMR_return'])*record['rows']==record['sign_lane_pairs']
            assert record['forward_T']==row['forward_T'] and record['return_T']==row['return_T']
        count=102463 if name in ('fixed13','defer13') else (103078 if name=='entry35' else 102469)
        assert row['rows']==count
        measurements[name]={k:v for k,v in row.items() if k not in ('forward_ops','return_ops','ledger','closing')}
        measurements[name]['both_T']=row['forward_T']+row['return_T']
    for cand,old in [('carry35','paired_gates'),('defer13','fixed13')]:
        for key in ('input_sha','output_sha','return_T','rows'):
            assert measurements[cand][key]==measurements[old][key]
        assert d[cand]['local_drop_T']==measurements[old]['both_T']-measurements[cand]['both_T']
    assert d['carry35']['local_drop_T']==18215 and d['defer13']['local_drop_T']==20634
    assert measurements['defer13']['open_signs_at_phase']==1725
    assert measurements['entry35']['both_T']==3277
    if 'bridge35' in d:
        assert measurements['bridge35']['both_T']==measurements['carry35']['both_T']+measurements['entry35']['both_T']==94030
        assert measurements['bridge35']['first_sha']==measurements['carry35']['output_sha']
    if 'direct35' in d:
        assert measurements['direct35']['both_T']==measurements['rot35']['both_T']+94030
        assert measurements['direct35']['input_sha']==measurements['rot35']['input_sha']
        assert measurements['direct35']['reversed_sha']==measurements['rot35']['output_sha']
    if 'idle35' in d:
        assert measurements['idle35']['input_sha']==measurements['carry35']['input_sha']
    frames={}
    for spec,label in [('terminal_sweep','physical'),('frame35','pre'),('frame35','post'),('dual_frame35','pre'),('dual_frame35','post')]:
        z=d[spec][label]
        assert z['rows']==103078 and z['peak_Q']<=889
        assert z['failed_phases']==z['failed_values']==z['unclean_scratch']==0
        assert z['rows']*(z['HMR_forward']+z['HMR_return'])==z['sign_lane_pairs']
        frames[spec+'_'+label]={k:v for k,v in z.items() if k not in ('forward_ops','return_ops')}
    assert d['terminal_sweep']['fixture_sha256']==d['terminal35']['fixture_sha256']==d['frame35']['fixture_sha256']
    assert d['dual_frame35']['fixture_sha256']==d['dual35']['fixture_sha256']
    assert d['dual35']['cohorts']['weighted']['stats']['gap_2']==356
    localparts={}
    for tag in ('regularized','dual'):
        with_sweep=tag=='regularized'
        cost=sum(x['forward_T']+x['return_T'] for k,x in frames.items() if k.startswith('dual_')!=with_sweep)
        localparts[tag]=dict(two_frames_including_triangle=cost,named_T=measurements['idle35']['both_T']+cost,
                            solver_scratch=31 if with_sweep else 37)
    assert localparts['regularized']['two_frames_including_triangle']==38204
    assert localparts['dual']['two_frames_including_triangle']==18048
    assert localparts['dual']['named_T']==118947
    roster=read(R9/'COUNCIL.json');reports={}
    for tag,a in roster.items():
        if not a['replayed']:continue
        assert a['status']=='delivered'
        assert (a['executed_model'],a['setting']) in (('gpt-6.3-astra','max'),('gemini-4-neon-xhigh','xhigh'),('gemini-4-neon','xhigh'))
        folder=R9/tag
        for key,path in [('script_sha256','check.py'),('receipt_sha256','receipt.json')]:assert digest(folder/path)==a[key]
        for j in (read(folder/'receipt.json')['PROJECTED'],read(folder/'handoff.json')):
            assert j['build'] is False and j['net_saving'] is None
        reports[tag]=dict(report=tag+'/REPORT.md',**a)
    budgets={}
    for k in ('300','290','285','280','275'):
        maximum=gate['limits'][k]['limit_exclusive']
        assert isclose(maximum,cert['charged_T']*int(k)*1e9/cert['official_score'],rel_tol=1e-12)
        rem0=maximum-gate['unchanged_Chien_mean']
        allowed={n:rem0-measurements[n]['both_T'] for n in ('bridge35','direct35','idle35') if n in measurements}
        for tag,cost in localparts.items():allowed['with_'+tag+'_frames']=rem0-cost['named_T']
        budgets[k]=dict(exclusive_mean_T=maximum,all_missing_assuming_Q889_and_archived_scan=allowed)
    return dict(schema='free_width_arch_09/1',CERTIFIED=cert,
                VERIFIED=dict(cohorts=conditions,physical=measurements,terminal_frames=frames,terminal_parts=localparts,local_T_reductions={k:d[k]['local_drop_T'] for k in ('defer13','carry35')},
                    orthogonal_references=dict(mirror=d['mirror_gates']['common']['rows'],packed_T=d['packed']['projection_T'],packed_Q=d['packed']['local_peak_Q']),
                    receipts={k:digest(files[k]) for k in docs}),
                PROJECTED=dict(budgets=budgets,reference_scan_mean=gate['unchanged_Chien_mean'],
                    scope='Each column is an alternative subtotal. No complete DQI score. Changing the scan, error factor or peak width changes the comparison.',
                    missing=['physical preparation of the tape from S','coherent longer gaps','the middle two-RHS solver in the chosen coordinates','Chien on that output','classical controls, full score and qualification'],
                    new_score=None,net_saving=None,full_T=None,full_Q=None,build=False,official_run=False,upload=False),
                replayed=reports)
if __name__=='__main__':
    dest=R9/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['VERIFIED']['receipts']),'programs,',len(doc['replayed']),'member replays',flush=True)
    print(doc['PROJECTED']['budgets']['285'],flush=True)
