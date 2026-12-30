# SPDX-License-Identifier: Apache-2.0
"""Validate costs from the actual simulated operations, both representations
of the input, dense bit masks, the previous reference and independent replays.
"""
from jet_four import *
from math import isclose
programs='jet_four joint_four joint_four_dense suffix_rank'.split()
def cost(r,n):
    assert r['rows']==n and r['failed_values']==r['failed_phases']==r['unclean_scratch']==0
    assert 852<=r['peak_Q']<=889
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
    files={k:ROOT14/'receipts'/(k+'.json') for k in programs}
    docs={k:read(f) for k,f in files.items()}
    for doc in docs.values():
        p=doc['PROJECTED']
        assert p['build'] is False and p['net_saving'] is None and p['new_score'] is None
    d={k:doc['VERIFIED'] for k,doc in docs.items()}
    assert cert['official_score']==306231705417.759 and cert['Q']==889
    assert cert['official_shots']==307200 and cert['phase_errors']==cert['value_errors']==0
    assert set(programs)=={q.stem for q in (ROOT14/'receipts').glob('*.json')}
    prev=read(R13/'RESULTS.json')
    assert prev['CERTIFIED']==cert
    simple=prev['VERIFIED']['continuous']['prepared']
    heads=d['jet_four'];h=heads['physical']
    assert cost(h,103732)==5642 and h['peak_Q']==877
    assert h['pending_at_phase']==240 and h['linear_ops']=={'CX':177559}
    assert sum(h['forward_by_index'])==h['forward_T']==2221
    assert sum(h['return_by_index'])==h['return_T']==3421
    assert h['sign_lane_pairs']==218355860
    assert h['input_sha']==prev['VERIFIED']['head']['physical']['input_sha']
    assert heads['cohorts']['synthetic']==dict(rows=648,skip2=63,skip3=56,all_zero=226)
    headcost=h['forward_T']+h['return_T']
    probes=d['joint_four']['physical'];dense=d['joint_four_dense']['physical']
    for k in ('forward_ops','return_ops','parts','pending_at_entry'):assert probes[k]==dense[k]
    for k,c,n in [('probes',probes,102944),('dense',dense,102400)]:
        assert cost(c,n)==241891 and c['peak_Q']==877
        old=simple[k]
        for field in ('phase_sha','phase_negative','output_sha','scan_T','nonzero_points','root_incidents'):
            assert c[field]==old[field]
        assert c['input_sha']!=old['input_sha'] and c['pending_at_entry']==2688
        assert c['forward_T']==old['forward_T']+h['forward_T']==92279
        assert c['return_T']==old['return_T']+h['return_T']==104567
        assert c['total_T']==old['total_T']+headcost
        for field,a in c['parts'].items():
            if field not in ('synthesis','undo_synthesis'):assert old['parts'][field]==a
    for field in ('mask_sha','support_sha','selector_lane_pairs','payload_basis_lane_pairs'):
        assert dense[field]==simple['dense'][field]
    assert dense['payload_basis_lane_pairs']==5031936000 and dense['selector_lane_pairs']==419328000
    assert dense['failed_selectors']==dense['failed_payload_coefficients']==0
    assert probes['sign_lane_pairs']==6915777920 and dense['sign_lane_pairs']==6879232000
    ranks=d['suffix_rank']
    assert ranks['sample']==2818 and len(ranks['all_state_ranks_including_one'])==33
    assert set(ranks['all_state_ranks_including_one'])=={841}
    assert ranks['pair_count']==len(ranks['new_binary_dimensions'])==528
    assert sum(ranks['differential_rank_deficits'].values())==528
    floor=docs['suffix_rank']['PROJECTED']['conditional_floor']
    for width,tbl in floor.items():
        for size,v in tbl.items():
            step=int(size);spare=int(width)-840
            best={35:0}
            for start in [*range(34,3,-1),0]:
                a=max(4,start)
                best[start]=min(best[k]+84*max(0,(ranks['new_binary_dimensions'][str((start,k))]-spare+11)//12)
                                  for k in range(a+1,min(a+step,35)+1))
            assert best[0]==v['min_both_T'] and v['cuts'][-1]==35
    continuous={'four_from_jet':dict(boundary='4 raw jets and 31 supplied later digits',
                 probes={k:v for k,v in probes.items() if not k.endswith('_ops')},dense={k:v for k,v in dense.items() if not k.endswith('_ops')})}
    roster=read(ROOT14/'COUNCIL.json');reports={}
    for tag,a in roster.items():
        if not a['replayed']:continue
        assert a['status']=='delivered'
        assert (a['executed_model'],a['setting']) in (('gpt-6.3-astra','max'),('gemini-4-neon-xhigh','xhigh'),('gemini-4-neon','xhigh'))
        folder=ROOT14/tag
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
        budgets[k]=dict(**rates['four_from_jet'],per_path=rates)
    return dict(schema='free_width_arch_14/1',CERTIFIED=cert,
              VERIFIED=dict(cohorts=prev['VERIFIED']['cohorts'],continuous=continuous,head=heads,
                       residual_pairs=ranks['pair_count'],rank_deficits=ranks['differential_rank_deficits'],
                       receipts={k:digest(f) for k,f in files.items()}),
              PROJECTED=dict(budgets=budgets,conditional_floor=floor,
                 scope='Price assumes zero-error reference factor and same width across unmeasured stages. Rank floors restricted to the given family of states.',
                 missing=['physically generate 31 digits while retaining the four lower jet coefficients','coherent choice of arithmetic and treatment of exceptional terminal pivots',
                          'contest control and classical bit ledger','integrated cost, tests, official qualification and reproducibility'],
                 new_score=None,net_saving=None,full_T=None,full_Q=None,build=False,official_run=False,upload=False),
              replayed=reports)
if __name__=='__main__':
    dest=ROOT14/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['VERIFIED']['receipts']),'programs,',len(doc['replayed']),'member replays',flush=True)
    print(doc['PROJECTED']['budgets']['285'],flush=True)
