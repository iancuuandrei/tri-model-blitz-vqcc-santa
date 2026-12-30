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
    base=ROOT.parent/'free_width_arch_28'
    cert=read(base/'RESULTS.json')['CERTIFIED']
    assert cert['Q']==889 and cert['official_score']==306231705417.759
    docs,items=members()
    def load(f):
        obj=read(f);p=obj['PROJECTED']
        assert not p['build'] and p['net_saving'] is p['new_score'] is p['full_Q'] is p['full_T'] is None
        assert p['upload'] is p['official_run'] is False
        return obj['VERIFIED']
    files={t:ROOT/'receipts'/(t+'.json') for t in ('last','terminal','safe4')}
    assert set(files.values())==set((ROOT/'receipts').glob('*.json'))
    v={k:load(f) for k,f in files.items()}
    dp=v['last']['physical'];z=v['safe4']['physical'];x=v['last']['challenging']
    prior=load(base/'receipts'/'final_pair.json')
    old=load(base/'receipts'/'linked4.json')['physical']
    check=load(base/'receipts'/'fixed_order.json')
    assert v['last']['order']==v['safe4']['order']==prior['order']==check['order']
    assert check['cohorts']['locked']['examples'][0]['first_failure']=='s3_div1_7'
    for earlier,r in ((prior['physical'],dp),(old,z)):
        for f in ('raw_sha','source_sha','padded_sha','scan_sha','opening'):assert earlier[f]==r[f],f
        for f in ('support_sha','phase_sha','mask_sha','selector_lane_pairs','payload_basis_lane_pairs'):
            assert earlier['scan'][f]==r['scan'][f],f
    assert dp['total_T']-prior['physical']['total_T']==587 and z['total_T']-old['total_T']==629
    for r,n,price in ((dp,103737,143824),(x,13,143824),(z,102400,212050)):
        assert r['rows']==n and r['total_T']==price==sum(r['ledger'].values())
        assert r['peak_Q']==877 and r['failed_values']==r['failed_phases']==r['unclean_scratch']==0
        assert r['ledger']['convert']==sum(r['forward_converter'].values())==43562
        assert r['ledger']['restore']==sum(r['return_converter'].values())==49484
        assert r['forward_converter']['last_and_centre']==4332 and r['return_converter']['last_and_centre']==4518
        assert r['scan']['scan_T']==44016 and r['scan']['closures']==259
        assert r['scan']['failed_payload_coefficients']==r['scan']['failed_selectors']==0
        assert r['scan']['selector_lane_pairs']==4025*n and r['scan']['payload_basis_lane_pairs']==4025*n*12
        assert r['lifetimes']['scan']['pending']==(3048 if r is z else 2040)
        assert r['sign_lane_pairs']==n*r['HMR']
        end=0
        for k,b in r['lifetimes'].items():
            assert b['start']==end and b['end']-b['start']==b['ops'].get('HMR',0)
            end=b['end']
            assert r['ledger'][k]==b['ops']['CCX']+b['ops'].get('CCZ',0)
        assert not b['pending'] and end==r['HMR']
    assert z['series_input_digits']==4 and z['prepared_q_digits']==31
    stress=v['terminal'];p=stress['physical']
    assert stress['branch']==25600 and p['rows']==102400 and p['peak_Q']==877
    assert p['forward_T']==4332 and p['return_T']==4518
    for r in (v['last']['probe'],p):
        assert r['failed_values']==r['failed_phases']==r['unclean_scratch']==0
        assert r['sign_lane_pairs']==r['rows']*(r['HMR_forward']+r['HMR_return'])
    scales={}
    for width in (877,880,889):
        ratio=Fraction(str(cert['charged_T']))*889**2*10**9/(Fraction(str(cert['official_score']))*width**2)
        scales[str(width)]={}
        for goal in (275,280,285,290,300):
            k=ceil(ratio*goal)-1
            scales[str(width)][str(goal)]=dict(total_T=k,room_DP_T=k-dp['total_T'],room_mixed_T=k-z['total_T'])
    assert scales['877']['285']==dict(total_T=311056,room_DP_T=167232,room_mixed_T=99006)
    return dict(schema='free_width_arch_29/1',CERTIFIED=cert,
        VERIFIED=dict(pair=dp,mixed=z,special_cases=x,terminal=stress,order=v['last']['order'],
                   receipts={tag:digest(f) for tag,f in files.items()}),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
            official_run=False,upload=False,scenarios=scales,
            missing=['31 q digits and their inverse, controls for odd jumps',
              'S3 pivots at levels one through seven, global width, classical bits and qualification']),
        replayed=items)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
