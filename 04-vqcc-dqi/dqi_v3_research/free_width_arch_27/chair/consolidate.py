# SPDX-License-Identifier: Apache-2.0
"""Separate connected work, independently priced gates, and unpriced input operations."""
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
    previous=ROOT.parent/'free_width_arch_26'
    base=read(previous/'RESULTS.json')
    cert=base['CERTIFIED']
    assert cert['Q']==889 and cert['official_score']==306231705417.759
    docs,items=members()
    def load(f):
        obj=read(f);p=obj['PROJECTED']
        assert not p['build'] and p['net_saving'] is p['new_score'] is p['full_Q'] is p['full_T'] is None
        assert p['upload'] is p['official_run'] is False
        return obj['VERIFIED']
    files={x:ROOT/'receipts'/(x+'.json') for x in ('product','unit','first','spine','lower','whole18','combined','combined_scan')}
    assert set(files.values())==set((ROOT/'receipts').glob('*.json'))
    data={t:load(f) for t,f in files.items()}
    y=data['product'];u=data['unit'];a=data['first'];s=data['spine'];d=data['combined_scan']
    prior=base['VERIFIED']['physical'];z=d['physical']
    assert y['rows']==u['rows']==z['rows']==103737
    assert y['DP_sha']==u['DP_sha']==z['input_sha']==prior['input_sha']
    assert y['raw_sha']==a['physical']['raw_sha']==d['raw_sha']==base['VERIFIED']['same_raw']
    assert y['largest_W_digits']==18 and y['data_words_at_boundary']==u['max_boundary_words']==71
    assert not u['lower_diagonal_multiplies']
    for k,t in y['cohorts'].items():
        assert t['rows']==u['cohorts'][k]['rows']
        assert t['hashes']['original']==t['hashes']['restored']
        assert t['failed_value']==t['failed_return']==u['cohorts'][k]['failed']==0
    assert a['simple']+a['stop']+a['pending_jump']==103737
    assert a['simple']==103686 and a['pending_jump']==49 and a['stop']==2
    assert a['basis_tests']==1152 and a['full_tensor']==154 and a['last_tensor']==99
    def clean(r):
        assert r['failed_values']==r['failed_phases']==r['unclean_scratch']==0
        assert r['peak_Q']<=880 and r['rows']>=102400
        assert r['sign_lane_pairs']==r['rows']*(r['HMR_forward']+r['HMR_return']+r.get('scan_masks',0))
    h=a['physical'];clean(h);assert h['pending']==24 and h['peak_Q']==876
    assert h['forward_T']==192+84+16*154+99 and h['return_T']==228+126+16*154+99
    opening=h['forward_T']+h['return_T']
    assert opening==5756
    assert s['weighted']==102400 and len(s['cuts'])==34
    assert s['raw_sha']==y['cohorts']['weighted']['hashes']['original']
    assert s['fg_sha']==y['cohorts']['weighted']['hashes']['FG']
    for i in range(1,35):
        block=s['cuts'][str(i)];clean(block)
        assert block['pending']==24 and block['rows']==block['active']+block['idle']==102400
        assert block['active']==y['cohorts']['weighted']['events'][str(i)+'/0']
        L=35-i;k=(L+1)//2 if L!=2 else 2
        w=0
        for t in range(k//2,k):
            if 2*t+1<k or 2*t>=L:continue
            w+=84 if 2*t<k else 154 if 2*t+1<L else 99
        if L<=2:w=0
        assert w==block['transport_per_direction']
        assert block['forward_T']==42*(i+2)+w and block['return_T']==42*i+372+w
    assert s['isolated_total_T']==sum(r['forward_T']+r['return_T'] for r in s['cuts'].values())==110764
    assert s['high_total_T']==sum(2*r['transport_per_direction'] for r in s['cuts'].values())==45280
    assert s['sign_lane_pairs']==sum(r['sign_lane_pairs'] for r in s['cuts'].values())
    assert s['isolated_total_T']-s['high_total_T']==65484
    whole=data['whole18'];test=whole['physical']
    clean(test)
    assert test['rows']==102400 and test['peak_Q']==876 and test['pending']==24
    assert test['total_T']==test['forward_T']+test['return_T']==sum(test['ledger'].values())==39610
    q=s['cuts']['18']
    assert whole['overlap_T']==q['forward_T']+q['return_T']==test['ledger']['continuant']+test['ledger']['high']==3258
    assert whole['increment_T']==test['total_T']-whole['overlap_T']==36352
    low=data['lower']
    for name,value in [('interpolated',6930),('schoolbook',11088)]:
        check=low[name]
        assert check['rows']==102400 and check['peak_Q']==852 and check['HMR']==0
        assert check['failed_values']==check['failed_phases']==check['unclean_scratch']==0
        assert check['total_T']==check['ops']['CCX']==2*(check['unit_T']+check['frobenius_T'])==value
    assert low['saved']==4158
    syn=data['combined']['families'];assert len(syn)==3
    for v,ref in zip(syn,load(previous/'receipts'/'hybrid.json')['families'],strict=True):
        assert v['histories']==ref['histories']
        b=v['physical']
        for k in ('rows','input_sha','output_sha'):assert b[k]==ref['physical'][k],k
        assert b['rows']==42762 and b['peak_Q']==880
        assert b['forward_T']==62964==sum(b['forward_ledger'].values())
        assert b['return_T']==63576==sum(b['return_ledger'].values())
        assert b['pending_at_entry']==408 and b['sign_lane_pairs']==736276116
    clean(z)
    assert z['failed_selectors']==z['failed_payload_coefficients']==0
    for key in ('input_sha','output_sha','mask_sha','phase_sha','support_sha','selector_lane_pairs','root_incidents',
                'total_incidences','payload_basis_lane_pairs','scan_masks','rows','peak_Q','scan_ops','scan_T'):
        assert z[key]==prior[key],key
    assert d['opening']==base['VERIFIED']['opening'] and d['independent_triples']==5
    assert z['parts']['common']==62964 and z['parts']['undo_common']==63576
    assert z['pending_at_entry']==408 and z['peak_Q']==880
    assert z['forward_T']==858+62964+8166 and z['return_T']==8166+63576+858
    assert z['scan_T']==43971 and z['total_T']==sum(z['parts'].values())==188559
    assert prior['total_T']-z['total_T']==4740
    cuts=s['isolated_total_T']+opening
    assert cuts==116520
    partial=z['total_T']+cuts;assert partial==305079
    priced=partial+whole['increment_T'];assert priced==341431
    ceilings={}
    for q in (880,881,882,885,889,900):
        budget=cert['charged_T']*(889/q)**2*1e9/cert['official_score']
        ceilings[str(q)]={'unpriced_work_set_to_zero_B':partial/budget,'one_clock_completed_B':priced/budget,'targets':{
          str(b):dict(exclusive_T=budget*b,input_room_T=budget*b-z['total_T'],after_isolated_T=budget*b-partial,after_whole18_T=budget*b-priced) for b in (300,290,285,280,275)}}
    # Literal tariff screen. Only the k and k-1 low diagonals after position zero.
    diagonal=2*99*sum(2*((L+1)//2)-1 for L in range(1,35))
    assert diagonal==114444
    return dict(schema='free_width_arch_27/1',CERTIFIED=cert,
        VERIFIED=dict(physical=z,opening=d['opening'],raw_sha=y['raw_sha'],patterns=42762,
            synthetic_columns=3*42762,synthetic_signs=sum(v['physical']['sign_lane_pairs'] for v in syn),
            isolated_first=a,whole18=whole,isolated_normalized_low=low,isolated_FG_high={k:v for k,v in s.items() if k!='cuts'},
            word_rows=y['rows'],both_DP_hash=y['DP_sha'],data_words_only=71,
            receipts={x:digest(f) for x,f in files.items()}),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
            isolated_only_T=cuts,unconnected_partial_T=partial,with_one_complete_clock_T=priced,literal_diagonal_screen_T=diagonal,
            scenarios=ceilings,missing=['low Y product, pivot, coherent jump and linkage circuit',
                'terminal involution from FG to DP, width, phase and full controls',
                'arbitrary output jumps beyond 3, serialization and official qualification'],
            official_run=False,upload=False),
        replayed=items)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
