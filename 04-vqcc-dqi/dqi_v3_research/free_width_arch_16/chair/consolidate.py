# SPDX-License-Identifier: Apache-2.0
"""Validate costs from the actual simulated operations, both representations
of the input, dense bit masks, the previous reference and independent replays.
"""
from right import *
from math import isclose
programs='right reciprocal cells'.split()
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
    files={k:ROOT16/'receipts'/(k+'.json') for k in programs}
    docs={k:read(f) for k,f in files.items()}
    for doc in docs.values():
        p=doc['PROJECTED']
        assert p['build'] is False and p['net_saving'] is None and p['new_score'] is None
    d={k:doc['VERIFIED'] for k,doc in docs.items()}
    assert cert['official_score']==306231705417.759 and cert['Q']==889
    assert cert['official_shots']==307200 and cert['phase_errors']==cert['value_errors']==0
    assert set(programs)=={q.stem for q in (ROOT16/'receipts').glob('*.json')}
    assert cert==read(R15/'RESULTS.json')['CERTIFIED']
    old=read(ROOT13/'receipts'/'first_column.json')['VERIFIED']['physical']
    for k,n in [('physical',102944),('synthetic',4608)]:
        path=d['right'][k]
        assert cost(path,n)==65484 and path['peak_Q']==876
        assert path['pending_at_phase']==816 and path['HMR_forward']==816
    path=d['right']['physical']
    assert path['forward_T']==27846 and path['return_T']==37638
    assert path['input_sha']==old['input_sha'] and path['output_sha']!=old['output_sha']
    assert path['sign_lane_pairs']==493513536 and d['right']['difference_from_first_column_T']==3196
    words=d['reciprocal']
    cases={'weighted':(102400,0),'historical':(14,0),'directed':(664,134),'long_jumps':(648,578),'holdout':(6,6)}
    for k,(rows,jumps) in cases.items():
        w=words['cohorts'][k]
        assert w['counts']['rows']==rows and w['counts']['with_jump']==jumps
        assert sum(int(x)*cnt for x,cnt in w['active_blocks'].items())==w['counts']['marked']
        for field in ('failed_reciprocal_relation','failed_square_root','failed_word_restore'):assert w[field]==0
    assert sum(v[0] for v in cases.values())==103732
    p=words['weighted_points']
    assert p['incidences']==3178965 and p['failed']==0 and p['wrong_if_used_as_direct']==3178187
    assert p['support_sha']==read(R15/'receipts'/'narrow_weighted.json')['VERIFIED']['physical']['support_sha']
    cells=d['cells'];costs=docs['cells']['PROJECTED']['per_grid']
    assert cells['degree_witness']['top_rank']==12
    for name,key,t,q,deg in [('from_reciprocal','single',53,881,23),('from_factors','pair',106,883,34)]:
        c=cells[name]
        assert c['marked']==p['incidences']==sum(c['by_mask'].values())
        assert c['extra_selector_tests']==32*4096 and c['weighted_source_sha']==p['support_sha']
        assert c['failed_phases']==c['failed_values']==c['unclean_scratch']==0
        assert len(c['all_coordinates'])==12
        for ms in c['all_coordinates'].values():
            assert ms['T']==ms['ops']['CCX']+ms['ops']['CCZ']==t
            assert ms['peak_Q']==q and ms['hmr']==ms['ops']['HMR']
            assert ms['hmr']*(c['marked']+c['extra_selector_tests'])==c['sign_lane_pairs']
        assert costs[key]['conditional_min_T']==4095*(deg-2)
        assert costs[key]['isolated_repetition_T']==4095*t
    roster=read(ROOT16/'COUNCIL.json');reports={}
    for tag,a in roster.items():
        if not a['replayed']:continue
        assert a['status']=='delivered'
        assert (a['executed_model'],a['setting']) in (('gpt-6.3-astra','max'),('gemini-4-neon-xhigh','xhigh'),('gemini-4-neon','xhigh'))
        folder=ROOT16/tag
        for key,path in [('script_sha256','check.py'),('receipt_sha256','receipt.json')]:assert digest(folder/path)==a[key]
        for j in (read(folder/'receipt.json')['PROJECTED'],read(folder/'handoff.json')):
            assert j['build'] is False and j['net_saving'] is None
        reports[tag]=dict(report=tag+'/REPORT.md',**a)
    return dict(schema='free_width_arch_16/1',CERTIFIED=cert,
              VERIFIED=dict(right=d['right'],reciprocal=words,cells=cells,
                       receipts={k:digest(f) for k,f in files.items()}),
              PROJECTED=dict(separate_cells=costs,
                 scope='Independent phase gadgets on unrestricted local inputs. No lower bound on a shared computation.',
                 missing=['physical tape extraction','coherent odd jumps','direct amplitude readout without inverses at each grid point',
                          'contest control and classical bit ledger','integrated cost, tests, official qualification and reproducibility'],
                 new_score=None,net_saving=None,full_T=None,full_Q=None,build=False,official_run=False,upload=False),
              replayed=reports)
if __name__=='__main__':
    dest=ROOT16/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['VERIFIED']['receipts']),'programs,',len(doc['replayed']),'member replays',flush=True)
    print(doc['PROJECTED']['separate_cells'],flush=True)
