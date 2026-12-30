# SPDX-License-Identifier: Apache-2.0
"""Cross-check all gate receipts and recompute remaining budgets without scoring missing work."""
from dual_solver17 import *
from math import isclose

programs='common shared17 unwind17 split17 all_patterns carry17 full_path joint_unwind joint_split joint_carry dense_scan no_projection'.split()
pairings={'full_path':'common','joint_unwind':'unwind17','joint_split':'split17','joint_carry':'carry17'}
def physical(z,rows,scan):
    assert z['rows']==rows and 852<=z['peak_Q']<=889
    assert z['failed_phases']==z['failed_values']==z['unclean_scratch']==0
    assert z['sign_lane_pairs']==rows*(z['HMR_forward']+z['HMR_return']+z.get('scan_masks',0))
    for label in ('forward','return'):
        ops=z[label+'_ops']
        assert ops['CCX']+ops.get('CCZ',0)==z[label+'_T']
        assert ops['HMR']==z['HMR_'+label]
        if not scan:assert sum(z[label+'_ledger'].values())==z[label+'_T']
    if scan:
        assert z['nonzero_points']==4095 and z['scan_masks']==z['scan_T']==45045
        assert z['scan_ops']['HMR']==z['scan_ops']['CCX']==45045
        assert z['total_T']==sum(z['parts'].values())==z['forward_T']+z['return_T']+45045
    return {k:z[k] for k in ('rows','peak_Q','forward_T','return_T','HMR_forward','HMR_return','sign_lane_pairs','input_sha','output_sha')}

def collect():
    check7()
    cert=read(R9/'RESULTS.json')['CERTIFIED']
    gate=rec8('handoff_budget')['PROJECTED']
    files={k:ROOT10/'receipts'/(k+'.json') for k in programs}
    docs={k:read(f) for k,f in files.items()}
    for doc in docs.values():
        p=doc['PROJECTED']
        assert p['build'] is False and p['net_saving'] is None and p['new_score'] is None
    d={k:doc['VERIFIED'] for k,doc in docs.items()}
    assert cert['official_score']==306231705417.759 and cert['Q']==889
    assert cert['official_shots']==307200 and cert['phase_errors']==cert['value_errors']==0
    core={};paired={}
    def rec(k):return d[k]['physical']
    for k in ('common','shared17','unwind17','split17','carry17'):
        r=rec(k);v=physical(r,102468,False)
        for tag in ('input_sha','output_sha'):assert v[tag]==rec('common')[tag]
        assert d[k]['cohorts']==d['common']['cohorts']
        v['both_T']=r['forward_T']+r['return_T']
        v['local_drop_T']=d[k].get('local_drop_T',0)
        core[k]=v
        assert v['both_T']+v['local_drop_T']==core['common']['both_T']
    assert core['carry17']['both_T']==132382
    assert d['carry17']['histories']==d['all_patterns']['histories']
    assert d['carry17']['histories']['patterns']==6764
    for p,k in ((rec('all_patterns'),'split17'),(d['carry17']['synthetic'],'carry17')):
        physical(p,20292,False)
        for f in ('forward_ledger','return_ledger','peak_Q'):assert p[f]==rec(k)[f]
        for h in ('input_sha','output_sha'):assert p[h]==rec('all_patterns')[h]
    cohorts=d['full_path']['cohorts']
    for c,count in (('historical',14),('directed',664),('weighted',102400)):
        r=cohorts[c];u=r['counts'];z=d['common']['cohorts'][c]
        assert count==z['rows']==u['rows']==sum(u[k] for k in ('supported','first_only','second_only','neither'))
        assert z['linked']==u['supported']+u['second_only']
        parent=read(R9/'receipts'/'idle35.json')['VERIFIED']['cohorts'][c]
        assert parent['linked']==u['supported']+u['first_only']
        if c!='directed':
            assert u['supported']==count and r['hashes']['tape']==parent['hashes']['supported_tape']
        dual=read(R9/'receipts'/'dual35.json')['VERIFIED']['cohorts'][c]
        if c!='directed':assert r['hashes']['normalized_padded']==dual['hashes']['all_D_K']
        alt=d['no_projection']['cohorts'][c]
        assert alt['counts']['rows']==count and alt['counts']['failed']==0
        assert alt['hashes']['D_Kcanonical']==dual['hashes']['all_D_K']
    assert cohorts['weighted']['counts']['terminal_doubles']==356
    assert cohorts['weighted']['counts']['paired_doubles']==731
    for k,name in pairings.items():
        r=rec(k);v=physical(r,102447,True)
        assert d[k]['cohorts']==cohorts
        for tag in ('input_sha','output_sha','root_incidents','phase_sha','phase_negative','mask_exponents','scan_ops'):assert r[tag]==rec('full_path')[tag]
        parts=r['parts'];assert r['peak_Q']==889 and r['root_incidents']==3179693
        assert parts['common']==core[name]['forward_T'] and parts['undo_common']==core[name]['return_T']
        assert r['total_T']==core[name]['both_T']+118947+45045
        drop=d[k].get('local_drop_T',0)
        assert drop==rec('full_path')['total_T']-r['total_T']==core[name]['local_drop_T']
        paired[k]=dict(**v,solver=name,parts=parts,total_T=r['total_T'],local_drop_T=drop,
                         root_incidents=r['root_incidents'],phase_sha=r['phase_sha'],mask_exponents=r['mask_exponents'])
    winner=paired['joint_carry']
    assert winner['total_T']==296374 and winner['local_drop_T']==49002
    dense=rec('dense_scan');physical(dense,102400,True)
    assert d['dense_scan']['cohort']==cohorts['weighted']
    for k in ('parts','total_T','peak_Q','forward_ops','return_ops'):assert dense[k]==rec('joint_carry')[k]
    assert dense['payload_basis_lane_pairs']==12*dense['selector_lane_pairs']==4095*12*102400
    assert dense['failed_payload_coefficients']==dense['failed_selectors']==0
    assert dense['root_incidents']==3178965
    roster=read(ROOT10/'COUNCIL.json');reports={}
    for tag,a in roster.items():
        if not a['replayed']:continue
        assert a['status']=='delivered'
        assert (a['executed_model'],a['setting']) in (('gpt-6.3-astra','max'),('gemini-4-neon-xhigh','xhigh'),('gemini-4-neon','xhigh'))
        folder=ROOT10/tag
        for key,path in [('script_sha256','check.py'),('receipt_sha256','receipt.json')]:assert digest(folder/path)==a[key]
        for j in (read(folder/'receipt.json')['PROJECTED'],read(folder/'handoff.json')):
            assert j['build'] is False and j['net_saving'] is None
        reports[tag]=dict(report=tag+'/REPORT.md',**a)
    budgets={}
    for k in ('300','290','285','280','275'):
        maximum=gate['limits'][k]['limit_exclusive']
        assert isclose(maximum,cert['charged_T']*int(k)*1e9/cert['official_score'],rel_tol=1e-12)
        budgets[k]=dict(exclusive_mean_T=maximum,
                        available_for_all_missing_T=maximum-winner['total_T'])
    return dict(schema='free_width_arch_10/1',CERTIFIED=cert,
                VERIFIED=dict(cohorts=cohorts,core=core,continuous=paired,synthetic=d['carry17']['histories'],
                    unprojected_words=d['no_projection']['cohorts'],
                    dense_scan={k:v for k,v in dense.items() if not k.endswith('_ops')},
                    receipts={k:digest(f) for k,f in files.items()}),
                PROJECTED=dict(budgets=budgets,
                    scope='Full local scan including 4095 points. Assumes fixed Q=889 and reference zero-error factor. No total price until the source and controls are wired.',
                    missing=['physical transformation of the 70 moments into the paired input tape','longer degree gaps',
                          'competition control and classical bit ledger','integrated cost, tests, official qualification and reproducibility'],
                    new_score=None,net_saving=None,full_T=None,full_Q=None,build=False,official_run=False,upload=False),
                replayed=reports)
if __name__=='__main__':
    dest=ROOT10/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['VERIFIED']['receipts']),'programs,',len(doc['replayed']),'member replays',flush=True)
    print(doc['PROJECTED']['budgets']['285'],flush=True)
