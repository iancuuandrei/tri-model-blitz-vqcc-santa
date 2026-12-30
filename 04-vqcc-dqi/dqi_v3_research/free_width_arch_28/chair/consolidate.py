# SPDX-License-Identifier: Apache-2.0
"""Reconcile values, phase, simultaneous peak and exclusive input budgets."""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def members():
    docs={};items={}
    for tag,a in read(ROOT/'COUNCIL.json').items():
        if not a['replayed']:continue
        assert a['status']=='delivered'
        assert (a['executed_model'],a['setting']) in (('gpt-6.3-astra','max'),('gemini-4-neon-xhigh','xhigh'),('gemini-4-neon','xhigh'))
        folder=ROOT/tag
        for key,path in [('script_sha256','check.py'),('receipt_sha256','receipt.json')]:assert digest(folder/path)==a[key]
        hand=read(folder/'handoff.json')
        for d in (read(folder/'receipt.json')['PROJECTED'],hand):
            assert d['build'] is False and d['net_saving'] is None
        docs[tag]=hand;items[tag]=dict(report=tag+'/REPORT.md',handoff_sha256=digest(folder/'handoff.json'),**a)
    return docs,items

def collect():
    from math import ceil
    from fractions import Fraction
    lab=ROOT.parent
    previous=lab/'free_width_arch_27'
    cert=read(previous/'RESULTS.json')['CERTIFIED']
    certdoc=read(lab.parent/'dqi_astra76_grandfusion_q889'/'RESULTS.json')
    assert cert['Q']==certdoc['Q']==889 and cert['official_score']==certdoc['official_mean_score']==306231705417.759
    assert cert['charged_T']==certdoc['official_mean_T']
    assert cert['kmb_digest_archived']==certdoc['sha256']
    docs,items=members()
    def load(f):
        obj=read(f);p=obj['PROJECTED']
        assert not p['build'] and p['net_saving'] is p['new_score'] is p['full_Q'] is p['full_T'] is None
        assert p['upload'] is p['official_run'] is False
        return obj['VERIFIED']
    names='clip squarefree singular marginal dense_p dense_a pair_scan tape_scan idle28 woven_pivots woven conjugate start4 joint4 fresh reorder order_samples orders fixed_order jump_replay linked4 final_pair'.split()
    filename=dict(squarefree='transfer',idle28='prefix')
    files={x:ROOT/'receipts'/(filename.get(x,x)+'.json') for x in names}
    assert set(files.values())==set((ROOT/'receipts').glob('*.json'))
    data={t:load(f) for t,f in files.items()}
    old=load(previous/'receipts'/'combined_scan.json')
    prior=old['physical']
    p=data['pair_scan'];t=data['tape_scan'];w=data['woven'];v=data['conjugate']['physical'];z=data['joint4']
    clip=data['clip'];pair=data['squarefree'];exam=data['singular']
    assert p['rows']==clip['rows']==pair['rows']==prior['rows']==103737
    assert p['source_sha']==p['pair_sha']==clip['source_sha']==prior['input_sha']
    assert p['raw_sha']==old['raw_sha']==clip['raw_sha']==pair['raw_sha']==data['start4']['raw_sha']
    assert p['padded_sha']==clip['output_sha']==pair['variants']['P']['padded_sha']
    assert p['scan_sha']==pair['variants']['P']['output_sha']
    assert clip['adapter_source']==digest(lab/'free_width_arch_24'/'neon_compat'/'check.py')
    assert sum(clip['histogram'].values())==103737 and set(map(int,clip['histogram']))==set(range(36))
    assert clip['histogram']==pair['histogram']
    assert [r['total_T'] for r in clip['measurements']]==[6804,6762,6656,6624,6624,6624]
    assert [r['peak_Q'] for r in clip['measurements']]==[876,877,880,881,881,881]
    def clean(x):
        assert x['failed_values']==x['failed_phases']==x['unclean_scratch']==0
        if 'HMR_forward' in x:
            assert x['rows']*(x['HMR_forward']+x['HMR_return'])==x['sign_lane_pairs']
    for rec in clip['measurements']:
        clean(rec)
        assert not rec['pending_at_phase'] and rec['forward_T']==rec['return_T']==sum(rec['parts'].values())
    assert pair['direct_failed_weighted']==pair['direct_h_at_least_two']==90078
    assert pair['weighted_rows']==102400
    assert p['opening']==old['opening']
    for tag in ('P','A'):
        f=pair['variants'][tag];d=data['dense_'+tag.lower()]
        clean(f['adapter'])
        assert f['adapter']==clip['measurements'][0]
        assert f['reasons']==dict(ok=103737) and not f['failures']
        assert f['checked_incidences']==f['incidences']==3210509 and not f['unresolved_incidences']
        r=d['physical'];assert r['peak_Q']==876 and r['scan_T']==44031
        assert f['output_sha']==r['input_sha']==r['return_sha'] and f['input_sha']==d['source_sha']
        assert d['opening']==p['opening']
        for field in ('mask_sha','phase_sha','support_sha','selector_lane_pairs','root_incidents','total_incidences'):
            assert r[field]==p['scan'][field]==prior[field]
    for r,rows,cap,total in ((p,103737,876,145683),(t,102400,877,214306),(w,102400,876,207559),
                              (v,102400,876,207559),(z,102400,876,213867)):
        clean(r);lg=r['ledger'];steps=r['lifetimes'];sc=r['scan']
        assert rows==r['rows'] and cap==r['peak_Q'] and total==sum(lg.values())==r['total_T']
        assert r['sign_lane_pairs']==r['HMR']*rows
        assert lg['convert']==sum(r['forward_converter'].values())==44496
        assert lg['restore']==sum(r['return_converter'].values())==50352
        idx=0
        for key,row in steps.items():
            assert row['start']==idx and row['end']-idx==row['ops'].get('HMR',0)
            assert row['ops'].get('CCX',0)+row['ops'].get('CCZ',0)==lg[key]
            idx=row['end']
        assert idx==r['HMR'] and row['pending']==0 and row['live']==(852 if r is p else 840)
        assert sc['scan_T']==lg['scan']==44275-sc['closures'] and sc['accumulators']==cap-863
        assert sc['nonzero_points']==4025 and sc['omitted']==70 and sc['selector_lane_pairs']==4025*rows
        assert sc['payload_basis_lane_pairs']==12*4025*rows and sc['failed_selectors']==sc['failed_payload_coefficients']==0
        assert r['opening']['T']==r['opening']['failed']==0
        assert steps['convert']['pending']==steps['scan']['pending']==2016+(0 if r is p else 816)+(192 if r is z else 0)
        if r is not p:
            assert not r['non_simple_on_cohort'] and r['opening']==t['opening'] and r['raw_sha']==t['raw_sha']
            for field in ('phase_sha','support_sha','mask_sha','root_incidents','total_incidences'):
                assert sc[field]==t['scan'][field]
        if r in (v,w,z):assert not r['adapter_each_way'] and 'adapt' not in lg and 'unadapt' not in lg
    assert t['source_sha']==w['source_sha'] and t['pair_sha']==w['pair_sha']
    assert w['total_T']-t['total_T']==-6762+15
    assert prior['total_T']-p['total_T']==42876
    for test in (data['idle28'],data['conjugate']['synthetic']):
        clean(test)
        assert test['rows']==4608 and test['peak_Q']==876 and test['forward_T']+test['return_T']==68680
    first=data['start4'];clean(first)
    assert first['peak_Q']==876 and first['pending']==192 and first['rows']==103737
    assert first['total_T']==sum(first['forward_positions'])+sum(first['reverse_positions'])==6308
    assert z['reference_tape_sha']==v['source_sha'] and z['pair_sha']==v['pair_sha'] and z['padded_sha']==v['padded_sha']
    assert z['prepared_q_digits']==31 and z['series_input_digits']==4
    assert z['total_T']==first['total_T']+v['total_T'] and z['scan_sha']==v['scan_sha']
    assert exam['default_failures']==8 and not exam['singular_after_fixed_scale']
    assert all(1<=len(x['bad_scalings_at_first_division'])<=8 for x in exam['construction'])
    assert exam['prior']['R25_gap']==15 and set(exam['prior']['padded_outcomes'])=={'ok'}
    a=data['marginal'];b=data['woven_pivots']
    assert a['rows']==b['rows']==2048000 and a['original_support_sha']==b['original_support_sha']
    assert a['failed']=={'1':0,'2':1} and b['failed']=={'1':1,'2':3}
    fresh=data['fresh'];assert fresh['rows']==sum(fresh['histogram'])==1024000
    assert fresh['counts']['unsupported_union']==len(fresh['cases'])
    assert fresh['counts']['simple_excluded']==sum(bool(row['first_nonunit']) for row in fresh['cases'])
    assert fresh['counts']['converter_failed']==sum(row['converter']!='ok' for row in fresh['cases'])
    for alt in (data['reorder']['physical'],data['reorder']['extra']):
        clean(alt)
        assert alt['peak_Q']==876 and alt['total_T']==145683
        assert alt['sign_lane_pairs']==alt['rows']*alt['HMR']
    assert data['reorder']['physical']['opening']==p['opening']
    assert data['reorder']['extra']['rows']==11
    j=data['jump_replay']['check']
    assert j['rows']==102403 and j['peak_Q']==880 and j['total_T']==111380
    assert j['sign_lane_pairs']==j['rows']*(j['hmr_forward']+j['hmr_return'])
    assert j['failed_value']==j['failed_return']==j['failed_phase']==j['unpaid']==0
    assert data['jump_replay']['blocks']['3']==2
    assert docs['max_jumps']['profiles']['3']['total_T']==j['total_T']
    assert docs['max_jumps']['profiles']['35']['total_T']==283519
    assert docs['max_cross']['isolated_T']==92402
    ords=data['orders'];o=data['order_samples']['cohorts'];locked=data['fixed_order']['cohorts']
    assert ords['states']==256 and ords['edges']==1024 and ords['orders']==40320 and ords['all_pass']==34440
    assert len(ords['input_ids'])==12 and ords['joins']==9163
    for name in ('marginal','fresh','blind'):
        assert locked[name]['sha']==o[name]['sha'] and locked[name]['failures']==0
    assert o['marginal']['sha']==a['original_support_sha'] and o['fresh']['sha']==fresh['support_sha']
    assert locked['locked']['rows']==2048000 and locked['locked']['failures']==1
    assert locked['locked']['examples'][0]['first_failure']=='s3_div1_7'
    best=data['linked4']['physical'];fp=data['final_pair']['physical']
    assert data['linked4']['order']==data['reorder']['order']==data['order_samples']['order']
    assert data['final_pair']['order']==data['fixed_order']['order']
    assert best['rows']==102400 and fp['rows']==103737
    for new,base in ((best,z),(fp,p)):
        for f in ('raw_sha','source_sha','padded_sha','scan_sha','opening','scan'):assert new[f]==base[f]
        assert base['total_T']-new['total_T']==2446
    for r in (best,fp,data['final_pair']['extra']):
        clean(r)
        assert r['peak_Q']==876 and r['total_T']==sum(r['ledger'].values())
        assert r['ledger']['convert']==sum(r['forward_converter'].values())==43240
        assert r['ledger']['restore']==sum(r['return_converter'].values())==49162
        assert r['ledger']['scan']==r['scan']['scan_T']==44031
        assert r['HMR']*r['rows']==r['sign_lane_pairs']
        assert r['scan']['failed_selectors']==r['scan']['failed_payload_coefficients']==0
        assert r['lifetimes']['scan']['pending']==(3060 if r is best else 2052)
        assert list(r['lifetimes'].values())[-1]['pending']==0
    assert best['total_T']==211421 and fp['total_T']==143237 and prior['total_T']-fp['total_T']==45322
    assert data['final_pair']['extra']['rows']==12
    scenarios={}
    for width in (876,877,880,889):
        ratio=Fraction(str(cert['charged_T']))*889**2*10**9/(Fraction(str(cert['official_score']))*width**2)
        scenarios[str(width)]={}
        for goal in (275,280,285,290,300):
            k=ceil(ratio*goal)-1
            scenarios[str(width)][str(goal)]=dict(total_T=k,room_DP_T=k-fp['total_T'],room_tape_T=k-v['total_T'],room_mixed_T=k-best['total_T'])
    assert scenarios['876']['285']==dict(total_T=311766,room_DP_T=168529,room_tape_T=104207,room_mixed_T=100345)
    return dict(schema='free_width_arch_28/1',CERTIFIED=cert,
        VERIFIED=dict(pair=fp,initial_pair=p,old_pair_T=prior['total_T'],pair_reduction_T=45322,old_pair_Q=880,
            tape=t,folded=w,folded_reduction_T=6747,conjugate=v,first_four=first,previous_mixed=z,mixed=best,order_screen=ords,locked_sample=locked['locked'],triple_column=j,
            old_family_marginal=a['failed'],changed_family_marginal=b['failed'],examples=exam['default_failures'],
            fresh_domain=fresh['counts'],receipts={tag:digest(f) for tag,f in files.items()}),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
            official_run=False,upload=False,scenarios=scenarios,
            missing=['31 higher q digits from raw moment series and return, or complete raw DP',
              'coherent non-simple tape steps, inherited singular pivots and qualification',
              'whole-circuit peak width, classical-bit count and official score']),
        replayed=items)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
