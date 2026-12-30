# SPDX-License-Identifier: Apache-2.0
"""Validate costs from the actual simulated operations, both representations
of the input, dense bit masks, the previous reference and independent replays.
"""
from place import *
from math import isclose
programs='marker digit quadratic joint_quad quad_dense small_core joint_small small_dense deferred joint_deferred deferred_dense monic monic_dense exceptional second_support negative'.split()
def cost(r,n):
    assert r['rows']==n and r['failed_values']==r['failed_phases']==r['unclean_scratch']==0
    assert 852<=r['peak_Q']<=889
    masks=0;t=0
    for p in ('forward','return','scan'):
        if p+'_ops' not in r:continue
        op=r[p+'_ops']
        assert op['CCX']+op.get('CCZ',0)==r[p+'_T']
        assert op['HMR']==r['HMR_'+p if p!='scan' else 'scan_masks']
        masks+=op['HMR'];t+=r[p+'_T']
    assert masks*n==r['sign_lane_pairs']
    if 'parts' in r:assert sum(r['parts'].values())==t==r['total_T']
    return t

def collect():
    check7()
    cert=read(ROOT10/'RESULTS.json')['CERTIFIED']
    gate=rec8('handoff_budget')['PROJECTED']
    files={k:ROOT12/'receipts'/(k+'.json') for k in programs}
    docs={k:read(f) for k,f in files.items()}
    for doc in docs.values():
        p=doc['PROJECTED']
        assert p['build'] is False and p['net_saving'] is None and p['new_score'] is None
    d={k:doc['VERIFIED'] for k,doc in docs.items()}
    assert cert['official_score']==306231705417.759 and cert['Q']==889
    assert cert['official_shots']==307200 and cert['phase_errors']==cert['value_errors']==0
    atlas=d['exceptional']['directed']
    assert atlas['covered']==2048 and atlas['chosen_place']['first_nonunit_m']==17
    assert atlas['chosen_place']['word_exchange_verified'] and len(atlas['chosen_place']['roots'])==6
    support=[d[tag]['support_holdout'] for tag in ('exceptional','second_support')]
    assert support[0]['seed']!=support[1]['seed']
    for group,n in zip(support,(1024000,5120000),strict=True):
        assert group['n']==sum(group['histogram'])==n
        assert group['nonzero_C_multiple_Q']==len(group['examples'])
        for case in group['examples']:
            assert case['word_exchange_verified'] and case['first_nonunit_m']==case['steps'][0]
    negative=d['negative']['cases']
    assert len(negative)==1+sum(i['nonzero_C_multiple_Q'] for i in support)
    assert all(r['local_T']==47 and r['paid_signs']==33 and r['unclean_control']==1 for r in negative)
    assert [r['m'] for r in negative]==[17]+[e['first_nonunit_m'] for s in support for e in s['examples']]
    prev=read(R11/'RESULTS.json')
    assert cert==prev['CERTIFIED']
    assert set(programs)==set(f.stem for f in (ROOT12/'receipts').glob('*.json'))
    for tag in ('max_place','max_pair24'):
        r=prev['replayed'][tag];assert r['replayed']
        for k,f in [('script_sha256','check.py'),('receipt_sha256','receipt.json')]:assert r[k]==digest(R11/tag/f)
    m=d['marker']
    assert m['failed']==0 and m['weighted_rows']==102400 and m['sample_rows']==103078
    assert m['tests_over_all_nonzero_scales']==626535
    assert sum(a['sign_lane_pairs'] for a in m['per_clock'].values())==m['sign_lane_pairs']
    assert m['both_T_per_solve']==sum(a['forward_T']+a['return_T'] for a in m['per_clock'].values())==1574
    for i,z in m['per_clock'].items():
        assert z['rows']==103078 and not z['faults'] and z['peak_Q']<=876
        assert z['forward_T']==z['return_T']==(35 if i=='1' else 47)
        assert z['sign_lane_pairs']==2*z['HMR_per_direction']*z['rows']
    assert d['digit']['tensor_basis']==576
    assert sum(cost(r,115363) for r in d['digit']['ports'].values())==d['digit']['modes_T']==1956
    quad=d['quadratic']
    if (ROOT12/'tmp'/'K12.bin').exists():assert digest(ROOT12/'tmp'/'K12.bin')==quad['fixture_sha256']
    for name,n in (('historical',14),('directed',664),('weighted',102400)):
        c=quad['cohorts'][name]
        assert c['counts']['rows']==n and c['failed']==0
        assert c['hashes']['canonical']==read(R9/'receipts'/'dual35.json')['VERIFIED']['cohorts'][name]['hashes']['all_D_K']
    assert quad['cohorts']['weighted']['counts']['changed_K']==90078
    cores={}
    for name,q,price in (('quadratic',889,106828),('small_core',877,109708),('deferred',877,104476)):
        core=d[name];r=core['physical']
        assert cost(r,103078)==price and r['peak_Q']==q
        assert core['cohorts']==quad['cohorts']
        for k in ('input_sha','output_sha'):assert r[k]==quad['physical'][k]
        for k in ('forward','return'):
            ledger=r[k+'_ledger'];assert sum(ledger.values())==r[k+'_T']
            assert ledger['tails']==25368 and ledger['stop']==1574 and ledger['fold']==7308
            assert ledger['scalar']==288 and ledger['endpoint']==3228
        if name!='quadratic':assert core['extra_T_vs_quadratic']==price-106828
        cores[name]=dict(both_T=price,**{k:v for k,v in r.items() if not k.endswith('_ops')})
    assert cores['deferred']['pending_at_phase']==1632
    assert cores['deferred']['both_T']+16*(3*81+84)==cores['small_core']['both_T']
    assert costs_equal(cores['deferred'],(51590,52886))
    oracle=read(R11/'receipts'/'woven_dense.json')['VERIFIED']['physical']
    continuous={}
    for label,probe,dense,Q,amount,core in [
          ('quad','joint_quad','quad_dense',889,261419,'quadratic'),
          ('small','joint_small','small_dense',879,264936,'small_core'),
          ('late','joint_deferred','deferred_dense',879,259704,'deferred'),
          ('monic','monic','monic_dense',877,163477,None)]:
        a,b=d[probe]['physical'],d[dense]['physical']
        assert d[probe]['cohorts']==d[dense]['cohorts']
        assert cost(a,102469 if core else 103078)==cost(b,102400)==amount
        for k in ('peak_Q','forward_ops','return_ops','parts','pending_at_entry'):assert a[k]==b[k],k
        for r in (a,b):
            assert r['peak_Q']==Q and r['scan_T']==45045 and r['nonzero_points']==4095
            parts=r['parts']
            assert parts['inlet']==parts['undo_inlet']==(858 if core else 714)
            assert parts['outlet']==parts['undo_outlet']==(8166 if core else 6636)
            if core:
                assert parts['common']==cores[core]['forward_T']
                assert parts['undo_common']==cores[core]['return_T']
                assert parts['synthesis']==(37740 if Q==889 else 38847)
                assert parts['undo_synthesis']==(53758 if Q==889 else 53288)
                assert r['pending_at_entry']==(3057 if label=='late' else 1425)
            else:
                assert r['pending_at_entry']==1632
                assert parts['common']==51218 and parts['undo_common']==52514
        for k in ('mask_sha','support_sha','phase_sha','phase_negative','root_incidents','selector_lane_pairs','payload_basis_lane_pairs'):
            assert b[k]==oracle[k],k
        assert b['payload_basis_lane_pairs']==5031936000 and b['selector_lane_pairs']==419328000
        assert b['failed_selectors']==b['failed_payload_coefficients']==0
        assert b['root_incidents']==3178965
        if core:
            assert d[probe]['cohorts']==d['joint_quad']['cohorts']
            for doc,ref in [(a,d['joint_quad']['physical']),(b,d['quad_dense']['physical'])]:
                for k in ('input_sha','output_sha','scan_ops','phase_sha','phase_negative','root_incidents'):
                    assert doc[k]==ref[k],k
        else:
            assert a['root_incidents']==sum(c['counts']['roots'] for c in d[probe]['cohorts'].values())
            assert d[probe]['cohorts']['weighted']['counts']['initial_scale_not_unit']==102379
        continuous[label]=dict(boundary='paired tape' if core else 'direct monic D,P',
          probes={k:v for k,v in a.items() if not k.endswith('_ops')},dense={k:v for k,v in b.items() if not k.endswith('_ops')})
    weigh=d['joint_quad']['cohorts']['weighted']['counts']
    assert weigh['rows']==weigh['supported']==102400
    assert d['joint_quad']['cohorts']['directed']['counts']['excluded']==609
    assert d['joint_quad']['cohorts']['directed']['counts']['additional']==22
    winner=continuous['late']['probes']
    assert all(winner['peak_Q']**2*winner['total_T']<=v['probes']['peak_Q']**2*v['probes']['total_T'] for v in continuous.values() if v['boundary']=='paired tape')
    old=prev['VERIFIED']['continuous']['woven']['probes']
    assert (old['peak_Q'],old['total_T'])==(881,274976)
    roster=read(ROOT12/'COUNCIL.json');reports={}
    for tag,a in roster.items():
        if not a['replayed']:continue
        assert a['status']=='delivered'
        assert (a['executed_model'],a['setting']) in (('gpt-6.3-astra','max'),('gemini-4-neon-xhigh','xhigh'),('gemini-4-neon','xhigh'))
        folder=ROOT12/tag
        for key,path in [('script_sha256','check.py'),('receipt_sha256','receipt.json')]:assert digest(folder/path)==a[key]
        for j in (read(folder/'receipt.json')['PROJECTED'],read(folder/'handoff.json')):
            assert j['build'] is False and j['net_saving'] is None
        reports[tag]=dict(report=tag+'/REPORT.md',**a)
    budgets={}
    for k in ('300','290','285','280','275'):
        maximum=gate['limits'][k]['limit_exclusive']
        assert isclose(maximum,cert['charged_T']*int(k)*1e9/cert['official_score'],rel_tol=1e-12)
        rates={}
        for name,path in continuous.items():
            r=path['probes'];q=r['peak_Q'];t=r['total_T'];cap=maximum*(889/q)**2
            rates[name]=dict(Q=q,measured_segment_T=t,exclusive_mean_T=cap,available_for_all_missing_T=cap-t)
        budgets[k]=dict(**rates['late'],per_path=rates)
    return dict(schema='free_width_arch_12/1',CERTIFIED=cert,
              VERIFIED=dict(cohorts=d['joint_quad']['cohorts'],continuous=continuous,cores=cores,
                         directed_exception=atlas,support_tests=support,negative_controls=negative,monic_cohorts=d['monic']['cohorts'],marker_scale_cases=m['tests_over_all_nonzero_scales'],
                         local_drop_vs_woven_T=old['total_T']-winner['total_T'],
                         local_drop_vs_first_path_T=345376-winner['total_T'],
                         local_Q_drop_vs_woven=old['peak_Q']-winner['peak_Q'],
                         receipts={k:digest(f) for k,f in files.items()}),
              PROJECTED=dict(budgets=budgets,
                 scope='Independent input boundaries. Monic requires its own direct source. 4095 point scan included. Assumes the same peak holds globally and reference zero-error factor.',
                 missing=['physical transformation from the 70 moments at one of the two input boundaries','longer degree gaps on the tape path','nonzero polynomial pivot divisible by the chosen quadratic',
                          'competition control and classical bit ledger','integrated cost, tests, official qualification and reproducibility'],
                 new_score=None,net_saving=None,full_T=None,full_Q=None,build=False,official_run=False,upload=False),
              replayed=reports)
def costs_equal(record,expected):return (record['forward_T'],record['return_T'])==expected
if __name__=='__main__':
    dest=ROOT12/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['VERIFIED']['receipts']),'programs,',len(doc['replayed']),'member replays',flush=True)
    print(doc['PROJECTED']['budgets']['285'],flush=True)
