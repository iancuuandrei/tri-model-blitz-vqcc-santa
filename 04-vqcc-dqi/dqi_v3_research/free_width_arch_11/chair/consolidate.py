# SPDX-License-Identifier: Apache-2.0
"""Validate the common circuit boundary, all alternative costs and retained word evidence."""
from fold import *
from math import isclose

programs='fold ghost fold_gates recycle short_tail joint_shift shift_dense joint_short short_dense narrow qcore zero_core local_weave joint_narrow narrow_dense joint_woven woven_dense'.split()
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
    files={k:ROOT11/'receipts'/(k+'.json') for k in programs}
    docs={k:read(f) for k,f in files.items()}
    for doc in docs.values():
        p=doc['PROJECTED']
        assert p['build'] is False and p['net_saving'] is None and p['new_score'] is None
    d={k:doc['VERIFIED'] for k,doc in docs.items()}
    assert cert['official_score']==306231705417.759 and cert['Q']==889
    assert cert['official_shots']==307200 and cert['phase_errors']==cert['value_errors']==0
    fold=d['fold']['cohorts'];ghost=d['ghost'];gates=d['fold_gates']
    assert gates['cohorts']==ghost['cohorts']
    assert gates['physical']['input_sha']==ghost['src'] and gates['physical']['output_sha']==ghost['dst']
    assert cost(gates['physical'],102166)==106944 and gates['physical']['peak_Q']==876
    for cohort,n in (('weighted',102400),('directed',664),('historical',14)):
        assert sum(fold[cohort]['patterns'].values())==fold[cohort]['counts']['rows']==n
        assert fold[cohort]['failed']==0
        assert fold[cohort]['hashes']['canonical']==read(R9/'receipts'/'dual35.json')['VERIFIED']['cohorts'][cohort]['hashes']['all_D_K']
    assert fold['weighted']['counts']['gaps_above_one']==356
    assert fold['directed']['counts']['max_gap']==15
    assert ghost['cohorts']['weighted']['linked']==102044
    source=read(R9/'receipts'/'idle35.json')['VERIFIED']
    synth={}
    for tag in ('recycle','short_tail','narrow'):
        group=d[tag]
        assert group['cohorts']==source['cohorts']
        for field,n in (('physical',102469),('synthetic',1296)):
            z=group[field]
            t=cost(z,n)
            for k in ('input_sha','reversed_sha','last_sha'):assert source[field][k]==z[k]
            assert z['peak_Q']==(879 if tag=='narrow' else 889)
            assert t+group['local_drop_T']==100899
        synth[tag]={k:group['physical'][k] for k in ('rows','forward_T','return_T','permutation_T','sign_lane_pairs','peak_Q','pending_HMR_at_phase')}
        synth[tag].update(both_T=t,local_drop_T=group['local_drop_T'])
    assert synth['recycle']['both_T']==94270 and synth['short_tail']['both_T']==91498
    local=read(ROOT10/'max_shift'/'receipt.json')['VERIFIED']['programs']['shear']
    tag=read(ROOT10/'COUNCIL.json')['max_shift']
    assert tag['replayed'] and digest(ROOT10/'max_shift'/'receipt.json')==tag['receipt_sha256']
    assert cost(local['physical'],102468)==cost(local['synthetic'],20292)==121736
    probes=read(ROOT10/'receipts'/'joint_carry.json')['VERIFIED']
    dense=read(ROOT10/'receipts'/'dense_scan.json')['VERIFIED']
    continuous={}
    for label,probe,random,amt in (('shift','joint_shift','shift_dense',285728),('short','joint_short','short_dense',276327)):
        for mode,base,n in ((probe,probes,102447),(random,dense,102400)):
            z=d[mode]['physical']
            assert cost(z,n)==amt and z['peak_Q']==889 and z['scan_T']==45045
            assert d[mode]['cohorts']==probes['cohorts']
            assert d[mode]['local_drop_vs_carry_T']==296374-amt
            for k in ('input_sha','output_sha','scan_ops','phase_sha','phase_negative','root_incidents'):
                assert z[k]==base['physical'][k],k
            assert z['parts']['common']==z['parts']['undo_common']==60868
            assert z['parts']['inlet']==z['parts']['undo_inlet']==858
            assert z['parts']['outlet']==z['parts']['undo_outlet']==8166
            if label=='short':
                assert z['parts']['synthesis']==37740 and z['parts']['undo_synthesis']==53758
            else:
                assert z['parts']['synthesis']==41309 and z['parts']['undo_synthesis']==59590
        a,b=d[probe]['physical'],d[random]['physical']
        for k in ('forward_ops','return_ops','parts','pending_at_entry'):assert a[k]==b[k],k
        assert b['payload_basis_lane_pairs']==5031936000 and b['selector_lane_pairs']==419328000
        assert b['failed_selectors']==b['failed_payload_coefficients']==0
        assert b['support_sha']==dense['physical']['support_sha'] and b['mask_sha']==dense['physical']['mask_sha']
        continuous[label]=dict(probes={k:v for k,v in a.items() if not k.endswith('_ops')},
                               dense={k:v for k,v in b.items() if not k.endswith('_ops')})
    assert synth['narrow']['both_T']==92135
    for new,peak,price in ((d['qcore']['modes']['1'],880,122762),(d['zero_core']['modes']['0'],879,122828),(d['local_weave'],881,119748)):
        assert cost(new['physical'],102468)==cost(new['synthetic'],20292)==price
        for f in ('physical','synthetic'):
            assert new[f]['peak_Q']==peak
            for k in ('input_sha','output_sha'):assert new[f][k]==local[f][k]
    for label,probe,random,Q,amt in (('narrow','joint_narrow','narrow_dense',879,278056),('woven','joint_woven','woven_dense',881,274976)):
        for mode,base,n in ((probe,probes,102447),(random,dense,102400)):
            z=d[mode]['physical']
            assert cost(z,n)==amt and z['peak_Q']==Q and z['scan_T']==45045
            assert d[mode]['cohorts']==probes['cohorts']
            assert d[mode]['extra_T_at_lower_width']==amt-276327
            for k in ('input_sha','output_sha','scan_ops','phase_sha','phase_negative','root_incidents'):
                assert z[k]==base['physical'][k],k
            assert z['parts']['common']==z['parts']['undo_common']==(61414 if Q==879 else 59874)
            assert z['parts']['inlet']==z['parts']['undo_inlet']==858
            assert z['parts']['outlet']==z['parts']['undo_outlet']==8166
            assert z['parts']['synthesis']==38847 and z['parts']['undo_synthesis']==53288
        a,b=d[probe]['physical'],d[random]['physical']
        for k in ('forward_ops','return_ops','parts','pending_at_entry'):assert a[k]==b[k],k
        assert b['payload_basis_lane_pairs']==5031936000 and b['selector_lane_pairs']==419328000
        assert b['failed_selectors']==b['failed_payload_coefficients']==0
        assert b['support_sha']==dense['physical']['support_sha'] and b['mask_sha']==dense['physical']['mask_sha']
        continuous[label]=dict(probes={k:v for k,v in a.items() if not k.endswith('_ops')},
                               dense={k:v for k,v in b.items() if not k.endswith('_ops')})
    winner=continuous['woven']['probes']
    assert all(winner['peak_Q']**2*winner['total_T']<=v['probes']['peak_Q']**2*v['probes']['total_T'] for v in continuous.values())
    roster=read(ROOT11/'COUNCIL.json');reports={}
    for tag,a in roster.items():
        if not a['replayed']:continue
        assert a['status']=='delivered'
        assert (a['executed_model'],a['setting']) in (('gpt-6.3-astra','max'),('gemini-4-neon-xhigh','xhigh'),('gemini-4-neon','xhigh'))
        folder=ROOT11/tag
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
        budgets[k]=dict(**rates['woven'],per_path=rates)
    return dict(schema='free_width_arch_11/2',CERTIFIED=cert,
              VERIFIED=dict(cohorts=probes['cohorts'],continuous=continuous,synthesis=synth,
                            local_drop_vs_carry_T=296374-winner['total_T'],
                            local_drop_vs_first_path_T=345376-winner['total_T'],
                            fold_word_counts={k:v['counts'] for k,v in fold.items()},
                            fold_gate_scope=gates['scope'],fold_gates=gates['physical'],
                            receipts={k:digest(f) for k,f in files.items()}),
              PROJECTED=dict(budgets=budgets,
                 scope='4095 point scan included. Each path assumes its local peak holds globally and uses the reference zero-error factor. No score credited for unmeasured stages.',
                 missing=['physical transformation of the 70 moments into the paired input tape','longer degree gaps',
                          'competition control and classical bit ledger','integrated cost, tests, official qualification and reproducibility'],
                 new_score=None,net_saving=None,full_T=None,full_Q=None,build=False,official_run=False,upload=False),
              replayed=reports)
if __name__=='__main__':
    dest=ROOT11/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['VERIFIED']['receipts']),'programs,',len(doc['replayed']),'member replays',flush=True)
    print(doc['PROJECTED']['budgets']['285'],flush=True)
