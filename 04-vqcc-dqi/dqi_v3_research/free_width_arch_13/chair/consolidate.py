# SPDX-License-Identifier: Apache-2.0
"""Validate costs from the actual simulated operations, both representations
of the input, dense bit masks, the previous reference and independent replays.
"""
from placed import *
from math import isclose
programs='placed first_column twisted twisted_dense distribution odd blocks stream head mixed mixed_dense'.split()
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
    files={k:ROOT13/'receipts'/(k+'.json') for k in programs}
    docs={k:read(f) for k,f in files.items()}
    for doc in docs.values():
        p=doc['PROJECTED']
        assert p['build'] is False and p['net_saving'] is None and p['new_score'] is None
    d={k:doc['VERIFIED'] for k,doc in docs.items()}
    assert cert['official_score']==306231705417.759 and cert['Q']==889
    assert cert['official_shots']==307200 and cert['phase_errors']==cert['value_errors']==0
    assert set(programs)=={q.stem for q in (ROOT13/'receipts').glob('*.json')}
    past=read(ROOT12/'RESULTS.json')
    assert past['CERTIFIED']==cert and past['replayed']['max_bridge']['replayed']
    prev=past['VERIFIED']['continuous']['late']['dense']
    assert prev['total_T']==259704 and prev['peak_Q']==879
    base=d['placed']
    if (ROOT13/'tmp'/'placed.bin').exists():assert digest(ROOT13/'tmp'/'placed.bin')==base['fixture']
    cohorts=base['cohorts'];odd=d['odd']['cohorts']
    for k,n,l in [('historical',14,14),('directed',664,530),('weighted',102400,102400)]:
        c=cohorts[k];o=odd[k]
        assert c['counts']['rows']==o['counts']['rows']==n and c['counts']['supported']==l
        assert c['counts']['rejected']==o['counts']['extended']==n-l
        assert c['hashes']['raw']==c['hashes']['restored']
        assert o['hashes']['raw']==o['hashes']['restored']
        assert o['hashes']['simple']==c['hashes']['tape']
        assert c['counts']['roots']+c['counts']['idle']==35*l
    for g0 in odd.values():
        assert sum(int(k)*v for k,v in g0['histogram'].items())==g0['counts']['total_degree']
        assert g0['hashes']['raw']==g0['hashes']['restored']
    assert odd['weighted']['histogram']=={'1':3178965}
    assert odd['synthetic']['counts']['rows']==648 and set(map(int,odd['synthetic']['histogram']))==set(range(1,36,2))
    h=d['distribution']
    assert h['counts']=={'draws':1024000,'supported':1023994}
    assert h['support_sha']==past['VERIFIED']['support_tests'][0]['sha_labels']
    assert all(x['reference_roundtrip'] and x['degrees']['3']==1 for x in h['examples'])
    assert len(h['examples'])==odd['missed_draws']['counts']['extended']==6
    assert odd['missed_draws']['histogram']=={'1':170,'3':6}
    col=d['first_column']['physical'];art=d['first_column']['synthetic']
    assert cost(col,102944)==cost(art,4608)==68680
    for k in ('forward_ops','return_ops','peak_Q','pending_at_phase'):assert col[k]==art[k]
    assert (col['forward_T'],col['return_T'],col['peak_Q'],col['pending_at_phase'])==(29444,39236,877,816)
    bl=d['blocks'];rows=signs=0
    assert len(bl['local'])==289 and set(r['e'] for r in bl['local'].values())==set(range(1,18))
    assert bl['origins']['directed']=={'3':57,'5':39,'7':50} and bl['origins']['missing']=={'3':6}
    for r in bl['local'].values():
        k=r['r'];l=r['e']+1
        assert r['h']==2*l-1 and r['h']+k<=35
        assert cost(r,r['rows'])==(42*(2*k+2*l)+291*l+81+141*l*(l-1)//2 if k else 0)
        assert r['peak_Q']<=(876 if k else 852)
        rows+=r['rows'];signs+=r['sign_lane_pairs']
    assert rows==sum(sum(m.values()) for m in bl['origins'].values())==1168
    assert signs==682821
    assert cost(bl['forced'],102400)==3660 and bl['forced']['peak_Q']==876
    stream=d['stream'];sf=stream['physical']
    assert cost(sf,135768)==7928 and sf['peak_Q']==865
    assert stream['cohorts']['held_out']['jumps']==6 and stream['cohorts']['synthetic']['jumps']==153189
    head=d['head']['physical']
    assert cost(head,103732)==1214 and head['peak_Q']==877
    assert head['pending_at_phase']==72 and head['linear_ops']=={'CX':177559}
    continuous={}
    for k,probe,dense,t,billed in [('prepared','twisted','twisted_dense',236249,0),('two_from_jet','mixed','mixed_dense',237463,1214)]:
        a,b=d[probe]['physical'],d[dense]['physical']
        assert cost(a,102944)==cost(b,102400)==t
        for z in ('forward_ops','return_ops','parts','pending_at_entry'):assert a[z]==b[z]
        for x in (a,b):
            assert x['peak_Q']==877 and x['nonzero_points']==4095 and x['scan_T']==45045
            assert x['pending_at_entry']==2448+(72 if billed else 0)
            for name,val in x['parts'].items():
                if name not in ('synthesis','undo_synthesis'):assert prev['parts'][name]==val
            assert x['parts']['synthesis']==29444+(529 if billed else 0)
            assert x['parts']['undo_synthesis']==39236+(685 if billed else 0)
            assert x['total_T']==col['forward_T']+col['return_T']+167569+billed
        for field in ('phase_sha','phase_negative','root_incidents','mask_sha','support_sha','selector_lane_pairs','payload_basis_lane_pairs'):
            assert b[field]==prev[field]
        assert b['payload_basis_lane_pairs']==5031936000 and b['selector_lane_pairs']==419328000
        assert b['failed_selectors']==b['failed_payload_coefficients']==0
        assert b['root_incidents']==3178965 and a['root_incidents']==3191152
        if not billed:
            assert a['input_sha']==col['input_sha']
            assert d[probe]['cohorts']==d[dense]['cohorts']==cohorts
        else:
            for x,y in [(a,d['twisted']['physical']),(b,d['twisted_dense']['physical'])]:
                for field in ('phase_sha','phase_negative','output_sha','scan_ops'):assert x[field]==y[field]
                assert x['input_sha']!=y['input_sha']
        continuous[k]=dict(boundary='2 raw jet coordinates plus 33 prepared digits' if billed else '35 prepared q digits',
                      probes={i:j for i,j in a.items() if not i.endswith('_ops')},dense={i:j for i,j in b.items() if not i.endswith('_ops')})
    roster=read(ROOT13/'COUNCIL.json');reports={}
    for tag,a in roster.items():
        if not a['replayed']:continue
        assert a['status']=='delivered'
        assert (a['executed_model'],a['setting']) in (('gpt-6.3-astra','max'),('gemini-4-neon-xhigh','xhigh'),('gemini-4-neon','xhigh'))
        folder=ROOT13/tag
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
        budgets[k]=dict(**rates['two_from_jet'],per_path=rates)
    return dict(schema='free_width_arch_13/1',CERTIFIED=cert,
              VERIFIED=dict(cohorts=cohorts,continuous=continuous,odd=odd,holdout=h,stream=stream,head=d['head'],
                   isolated_blocks=dict(count=len(bl['local']),instances=rows,sign_lane_pairs=signs,origins=bl['origins'],forced=bl['forced']),
                   local_difference_before_input_price_T=prev['total_T']-236249,
                   receipts={k:digest(f) for k,f in files.items()}),
              PROJECTED=dict(budgets=budgets,
                 scope='New q tape. No global credit for simultaneous changes of boundaries. Price assumes zero-error reference factor and same width across unmeasured stages.',
                 missing=['physically generate the remaining 33 digits from the higher coefficients while preserving the first two','coherent choice of arithmetic and treatment of exceptional terminal pivots',
                          'contest control and classical bit ledger','integrated cost, tests, official qualification and reproducibility'],
                 new_score=None,net_saving=None,full_T=None,full_Q=None,build=False,official_run=False,upload=False),
              replayed=reports)
if __name__=='__main__':
    dest=ROOT13/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['VERIFIED']['receipts']),'programs,',len(doc['replayed']),'member replays',flush=True)
    print(doc['PROJECTED']['budgets']['285'],flush=True)
