# SPDX-License-Identifier: Apache-2.0
"""Assert the same boundary, support, mask family, phase and inverse as R25."""
import sys,json,hashlib
from pathlib import Path
from mask_proof import prove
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
    previous=ROOT.parent/'free_width_arch_25'
    cert=read(ROOT.parent/'free_width_arch_24'/'RESULTS.json')['CERTIFIED']
    assert cert['Q']==889 and cert['official_score']==306231705417.759
    docs,items=members()
    def load(f):
        obj=read(f);p=obj['PROJECTED']
        assert not p['build'] and p['net_saving'] is p['new_score'] is p['full_Q'] is p['full_T'] is None
        assert p['upload'] is p['official_run'] is False
        return obj['VERIFIED']
    files={x:ROOT/'receipts'/(x+'.json') for x in ('slim','direct','hybrid','hybrid_scan')}
    assert set(files.values())==set((ROOT/'receipts').glob('*.json'))
    data={t:load(f) for t,f in files.items()}
    old={x:previous/'receipts'/(x+'.json') for x in ('patterns','three_scan','inverted')}
    base={t:load(f) for t,f in old.items()}
    assert digest(old['three_scan'])=='dbb5d492bcb59ed8ac82031542c8fb05b900dbda0500b47463db6d6c67387649'
    assert digest(old['patterns'])=='b141780a7d4e3ab8831f9bfc552429eb6eb7328f5f09090fe0a89cc2d6d568ea'
    assert digest(previous/'tmp'/'boundary.bin')==base['inverted']['file_digest']
    for src,new in zip(base['patterns']['families'],data['slim']['families'],strict=True):
        assert src['histories']==new['histories']
        a=src['physical'];b=new['physical']
        for k in ('rows','input_sha','output_sha'):assert a[k]==b[k],k
        assert b['rows']==42762 and b['peak_Q']==880
        assert b['forward_T']==b['return_T']==69384
        assert b['sign_lane_pairs']==751413864==b['rows']*(b['HMR_forward']+b['HMR_return'])
        for d in ('forward_ledger','return_ledger'):
            assert sum(b[d].values())==69384
            diff={k:a[d][k]-b[d][k] for k in b[d] if a[d][k]!=b[d][k]}
            assert diff==dict(out_control=384,den_head=24,diagonal=330)
    u=base['three_scan'];v=data['direct']
    for key in ('opening','weighted_support','raw_sha','extra_rows','weighted','extra_series_checks','independent_triples'):
        assert u[key]==v[key],key
    a=u['physical'];b=v['physical']
    for k in ('input_sha','output_sha','mask_sha','phase_sha','support_sha','selector_lane_pairs','root_incidents',
              'total_incidences','payload_basis_lane_pairs','scan_masks','rows'):
        assert a[k]==b[k],k
    assert b['failed_values']==b['failed_phases']==b['unclean_scratch']==0
    assert b['failed_selectors']==b['failed_payload_coefficients']==0
    assert b['rows']==103737 and b['peak_Q']==880 and a['peak_Q']==882
    assert b['parts']['inlet']==858 and b['parts']['outlet']==8166 and b['parts']['common']==69384
    assert b['forward_T']==b['return_T']==858+8166+69384
    assert b['sign_lane_pairs']==b['rows']*(b['HMR_forward']+b['HMR_return']+b['scan_masks'])
    assert b['scan_T']==4025*11-304 and a['scan_T']==4025*11-334
    assert b['total_T']==sum(b['parts'].values())==b['forward_T']+b['return_T']+b['scan_T']==200787
    assert a['total_T']-b['total_T']==1446
    initial=b
    # Compare against an independently replayed arithmetic model. It assumes
    # a path-dependent schedule and gives no price for reversible control.
    hand=previous/'max_action'/'handoff.json'
    assert digest(hand)=='4479b530b78f6f951d122cafbd505bc64abb9692899a8dd122ff077e05b8f7b9'
    model=read(hand)['projected']
    assert model['tariffs']==dict(E=99,I=102,M=42)
    model=model['path_envelopes']['cancelled']['tensor']['max_over_compositions']
    assert model['blocks']==[1]*17 and model['proxy']==97386 and model['M_per_sense']==1078
    nominal=dict(prepare=84*model['tilt_M']+204,coefficients=84*model['den_M'],
        rows=84*model['data_M'],quotient=84*model['diagonal_M']+17*102,
        inverses=(model['I_down']+model['I_back']-19)*102,control=0)
    assert sum(nominal.values())==97386
    for src,new in zip(data['slim']['families'],data['hybrid']['families'],strict=True):
        assert src['histories']==new['histories']
        a=src['physical'];b=new['physical']
        for k in ('rows','input_sha','output_sha'):assert a[k]==b[k],k
        assert b['rows']==42762 and b['peak_Q']==880
        assert b['forward_T']==b['return_T']==65640
        assert b['sign_lane_pairs']==b['rows']*(b['HMR_forward']+b['HMR_return'])
        for d in ('forward_ledger','return_ledger'):
            assert sum(b[d].values())==65640
            diff={k:a[d][k]-b[d][k] for k in b[d] if a[d][k]!=b[d][k]}
            assert diff==dict(front=2448,rotation=2736,payload=-576,den_head=-288,den_tail=-576)
            assert sum(diff.values())==sum(2*(24*(n-2)-72) for n in range(6,18))==3744
        led=b['forward_ledger']
        measured=dict(prepare=2*led['prepare_both'],coefficients=2*(led['den_head']+led['den_tail']),
            rows=2*led['payload'],quotient=2*led['diagonal'],inverses=2*led['reciprocal'],
            control=2*sum(led[k] for k in ('front','out_control','rotation','flags')))
        assert sum(measured.values())==131280
    diffs={k:measured[k]-nominal[k] for k in measured}
    assert sum(diffs.values())==33894
    u=data['direct'];v=data['hybrid_scan']
    for k in ('raw_sha','opening','weighted_support','extra_series_checks','independent_triples','weighted','extra_rows'):
        assert u[k]==v[k],k
    b=v['physical']
    for k in ('input_sha','output_sha','mask_sha','phase_sha','support_sha','selector_lane_pairs','root_incidents',
              'total_incidences','payload_basis_lane_pairs','scan_masks','rows','peak_Q','scan_ops','scan_T'):
        assert initial[k]==b[k],k
    assert b['failed_values']==b['failed_phases']==b['unclean_scratch']==0
    assert b['failed_selectors']==b['failed_payload_coefficients']==0
    assert b['rows']==103737 and b['peak_Q']==880
    assert b['parts']['inlet']==858 and b['parts']['outlet']==8166 and b['parts']['common']==65640
    assert b['forward_T']==b['return_T']==858+8166+65640
    assert b['sign_lane_pairs']==b['rows']*(b['HMR_forward']+b['HMR_return']+b['scan_masks'])
    assert b['total_T']==sum(b['parts'].values())==b['forward_T']+b['return_T']+b['scan_T']==193299
    assert initial['total_T']-b['total_T']==7488 and base['three_scan']['physical']['total_T']-b['total_T']==8934
    ceilings={}
    for q in (880,882,889):
        ceilings[str(q)]={}
        for limit in (300,290,285,280,275):
            room=cert['charged_T']*(889/q)**2*limit*1e9/cert['official_score']-b['total_T']
            ceilings[str(q)][str(limit)]=dict(input_room_T=room,room_after_R23_partial_model_T=room-104544)
    return dict(schema='free_width_arch_26/1',CERTIFIED=cert,
        VERIFIED=dict(physical=b,mask_proof=prove(),intermediate=initial,opening=v['opening'],hybrid_gate_groups=measured,same_raw=v['raw_sha'],patterns=42762,synthetic_columns=3*42762,
            savings_vs_R25=dict(solver_T=8964,extra_scan_T=30,net_segment_T=8934,peak_Q_reduction=2),
            receipts={x:digest(f) for x,f in files.items()},previous_receipts={x:digest(f) for x,f in old.items()}),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
            missing=['raw-to-pair transformation and inverse with all controls and actual common peak',
                'degree drops beyond the tested family','full qualification'],
            word_proxy_T=nominal,difference_from_proxy_T=diffs,proxy_sha=digest(hand),budgets_after_measured_segment=ceilings,official_run=False,upload=False),
        replayed=items)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
