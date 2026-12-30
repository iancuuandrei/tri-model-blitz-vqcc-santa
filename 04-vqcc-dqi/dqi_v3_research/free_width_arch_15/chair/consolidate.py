# SPDX-License-Identifier: Apache-2.0
"""Validate costs from the actual simulated operations, both representations
of the input, dense bit masks, the previous reference and independent replays.
"""
from regression import *
from math import isclose
programs=('regression compact joint_compact joint_weighted merged grid joint_grid '
          'grid_weighted stack paths queue_fold two_words joint_narrow narrow_weighted').split()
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
    files={k:ROOT15/'receipts'/(k+'.json') for k in programs}
    docs={k:read(f) for k,f in files.items()}
    for doc in docs.values():
        p=doc['PROJECTED']
        assert p['build'] is False and p['net_saving'] is None and p['new_score'] is None
    d={k:doc['VERIFIED'] for k,doc in docs.items()}
    assert cert['official_score']==306231705417.759 and cert['Q']==889
    assert cert['official_shots']==307200 and cert['phase_errors']==cert['value_errors']==0
    assert set(programs)=={q.stem for q in (ROOT15/'receipts').glob('*.json')}
    assert cert==read(R14/'RESULTS.json')['CERTIFIED']
    roster12=read(ROOT12/'COUNCIL.json')['neon_regular']
    assert roster12['replayed']
    old=read(ROOT12/'neon_regular'/'receipt.json')['VERIFIED']
    prev=read(R14/'receipts'/'joint_four_dense.json')['VERIFIED']['physical']
    assert cost(prev,102400)==241891
    assert old['failed_values']==old['failed_phases']==old['unclean_scratch']==0
    cores={}
    for name,q,a,b in [('original',939,93090,91746),('compact',917,86034,87330),
                       ('merged',917,82362,83658),('grid',917,76146,77442),
                       ('stack',889,93284,94580),('queue_fold',889,88644,89940),
                       ('two_words',889,86964,88260)]:
        src=old if name=='original' else d[name]
        ref=src['reference_gates']
        dep=src['exceptional_gates' if name=='original' else 'directed_gates']
        for n,r,k in [(103078,ref,'reference_gates'),(3325,dep,'exceptional_gates')]:
            assert cost(r,n)==a+b
            for key in ('input_sha','output_sha'):assert r[key]==old[k][key]
            assert (r['forward_T'],r['return_T'],r['peak_Q'])==(a,b,q)
            if name!='original':
                assert r['pending_at_phase']==1632
                for direction in ('forward','return'):
                    assert sum(r[direction+'_ledger'].values())==r[direction+'_T']
        if name!='original':
            assert src['directed']['total_pairs']==95 and src['directed']['max_multiplicity']==8
            assert src['directed']['all_clocks_3_to_17_covered']
            assert src['reference']==d['compact']['reference']
        cores[name]=dict(Q=q,forward_T=a,return_T=b,both_T=a+b,
            sign_pairs_directed=dep['sign_lane_pairs'],sign_pairs_reference=ref['sign_lane_pairs'],
            drop_vs_original_T=184836-a-b,drop_vs_original_Q=939-q)
    assert d['merged']['removed_T']==dict(outer=4368,fold=2976,total=7344)
    assert d['grid']['removed_T']==12432
    assert d['queue_fold']['removed_T']==9280
    assert (d['two_words']['pairs_per_pass'],d['two_words']['removed_T'])==(28,3360)
    trace=d['paths']
    for k in ('single','run'):
        y=trace[k]
        assert y['paths']==12870 and y['max_height']==8 and y['failed']==0
        assert y['sign_lane_pairs']==y['paths']*(y['HMR_forward']+y['HMR_return'])
    assert trace['run']['checked_conditional_zero_words']==371034
    cases=d['regression']['cases']
    assert [r['m'] for r in cases]==[17,10,14,15,7,8,17,14]
    assert sum(r['rows'] for r in cases)==2768
    for c in cases:assert c['rows']==1+12*c['weight']
    paths={}
    for name,ex,wt in [('original','regression',None),('compact','joint_compact','joint_weighted'),
                       ('grid','joint_grid','grid_weighted'),('two_words','joint_narrow','narrow_weighted')]:
        core=cores[name]
        assert d[ex]['cases']==cases
        for key in ('core_input_sha','core_output_sha'):assert d[ex][key]==d['regression'][key]
        path=dict(boundary='4 raw jet terms, 31 supplied later digits')
        for k,r,n,base,num in [('regression',d[ex]['physical'],2768,d['regression']['physical'],86918),
                               ('weighted',d[wt]['physical'] if wt else None,102400,prev,3178965)]:
            if r is None:continue
            assert cost(r,n)==137415+core['both_T']
            assert r['peak_Q']==core['Q'] and r['scan_T']==45045 and r['root_incidents']==num
            assert r['nonzero_points']==4095 and r['selector_lane_pairs']==4095*n
            assert r['payload_basis_lane_pairs']==4095*n*12
            assert r['failed_payload_coefficients']==r['failed_selectors']==0
            assert r['parts']['common']==core['forward_T'] and r['parts']['undo_common']==core['return_T']
            for field in ('input_sha','output_sha','mask_sha','phase_sha','phase_negative','support_sha','scan_ops'):
                assert r[field]==base[field],(name,k,field)
            for field,v in r['parts'].items():
                if field not in ('common','undo_common'):assert v==prev['parts'][field]
            if k=='weighted':
                assert r['phase_sha']=='2f158af2fb9bd0855d13c76604c4e81b9d4833d8cef2e3eceec04862ee0f2889'
                assert r['pending_at_entry']==2688
            path[k]={key:v for key,v in r.items() if not key.endswith('_ops')}
        paths[name]=path
    roster=read(ROOT15/'COUNCIL.json');reports={}
    for tag,a in roster.items():
        if not a['replayed']:continue
        assert a['status']=='delivered'
        assert (a['executed_model'],a['setting']) in (('gpt-6.3-astra','max'),('gemini-4-neon-xhigh','xhigh'),('gemini-4-neon','xhigh'))
        folder=ROOT15/tag
        for key,path in [('script_sha256','check.py'),('receipt_sha256','receipt.json')]:assert digest(folder/path)==a[key]
        for j in (read(folder/'receipt.json')['PROJECTED'],read(folder/'handoff.json')):
            assert j['build'] is False and j['net_saving'] is None
        reports[tag]=dict(report=tag+'/REPORT.md',**a)
    budgets={}
    for k in ('300','290','285','280','275'):
        maximum=gate['limits'][k]['limit_exclusive']
        assert isclose(maximum,cert['charged_T']*int(k)*1e9/cert['official_score'],rel_tol=1e-12)
        rates={}
        for name,path in paths.items():
            r=path['regression'];q=r['peak_Q'];t=r['total_T'];cap=maximum*(889/q)**2
            rates[name]=dict(Q=q,measured_segment_T=t,exclusive_mean_T=cap,available_for_all_missing_T=cap-t)
        budgets[k]=dict(**rates['two_words'],per_path=rates)
    return dict(schema='free_width_arch_15/1',CERTIFIED=cert,
              VERIFIED=dict(cores=cores,paths=paths,regression_cases=cases,controls=trace,
                 weighted_count=102400,same_weighted_sample=True,reference_only_count=678,
                 original_kernel=roster12,receipts={k:digest(f) for k,f in files.items()}),
              PROJECTED=dict(budgets=budgets,
                 scope='Width held globally, reference zero-error factor, missing input and any other stages count against this residual.',
                 missing=['physically generate 31 digits from the remaining moments','coherent odd jumps in the input and synthesis',
                          'contest controls, classical bits, full cost, global correctness and qualification'],
                 new_score=None,net_saving=None,full_T=None,full_Q=None,build=False,official_run=False,upload=False),
              replayed=reports)
if __name__=='__main__':
    dest=ROOT15/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['VERIFIED']['receipts']),'programs,',len(doc['replayed']),'member replays',flush=True)
    print(doc['PROJECTED']['budgets']['285'],flush=True)
