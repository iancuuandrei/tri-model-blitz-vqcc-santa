# SPDX-License-Identifier: Apache-2.0
"""Join the direct moment hashes with the literal unweighted scan and compare phases with R20."""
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
    previous=read(ROOT.parent/'free_width_arch_20'/'RESULTS.json')
    cert=previous['CERTIFIED']
    assert cert['Q']==889 and cert['official_score']==306231705417.759
    docs,items=members()
    files={x:ROOT/'receipts'/(x+'.json') for x in ('port','continuous','gauge','coordinates')}
    assert set(files.values())==set((ROOT/'receipts').glob('*.json'))
    data={}
    for tag,f in files.items():
        doc=read(f);p=doc['PROJECTED']
        assert not p['build'] and p['net_saving'] is p['new_score'] is p['full_Q'] is p['full_T'] is None
        data[tag]=doc['VERIFIED']
    a=data['port'];v=data['continuous'];r=v['physical']
    assert a['rows']==103732 and a['reference_matches']==103078
    src=read(ROOT.parent/'free_width_arch_23'/'receipts'/'folded.json')['VERIFIED']
    for name,w in a['cohorts'].items():
        assert w['failed_values']==w['failed_roundtrip']==0
        assert w['hashes']['raw']==w['hashes']['restored']
        for k,f in src['cohorts'][name]['hashes'].items():assert w['hashes'][k]==f
    assert a['cohorts']['weighted']==v['word_interface']
    assert r['input_sha']==v['word_interface']['hashes']['DP'] and r['output_sha']==v['word_interface']['hashes']['DK']
    old=previous['VERIFIED']['continuous']['weighted']
    for k in ('rows','mask_sha','phase_sha','phase_negative','root_incidents','selector_lane_pairs','payload_basis_lane_pairs','support_sha','scan_T'):
        assert r[k]==old[k]
    assert r['rows']==102400 and r['peak_Q']==889 and r['pending_at_entry']==1632
    assert r['failed_selectors']==r['failed_payload_coefficients']==0
    assert r['failed_values']==r['failed_phases']==r['unclean_scratch']==0
    assert r['root_incidents']==3178965 and r['nonzero_points']==4095
    assert r['selector_lane_pairs']==419328000 and r['payload_basis_lane_pairs']==5031936000
    assert r['total_T']==sum(r['parts'].values())==221073
    assert all(t==old['parts'][k] for k,t in r['parts'].items())
    assert r['total_T']+old['parts']['synthesis']+old['parts']['undo_synthesis']==old['total_T']
    signs=0
    for d in ('forward','scan','return'):
        op=r[d+'_ops']
        assert op.get('CCX',0)+op.get('CCZ',0)==r[d+'_T']
        signs+=op.get('HMR',0)
    assert signs*r['rows']==r['sign_lane_pairs']
    rec=data['gauge'];z=rec['physical'];opening=rec['gauge']
    assert z['rows']==102400 and z['peak_Q']==889 and z['pending_at_entry']==1632
    assert z['omitted']==70 and z['nonzero_points']==4025 and z['closures']==379 and z['accumulators']==22
    assert z['total_incidences']==r['root_incidents'] and z['support_sha']==r['support_sha']
    assert z['failed_values']==z['failed_phases']==z['unclean_scratch']==0
    assert z['failed_selectors']==z['failed_payload_coefficients']==opening['failed']==0
    assert z['selector_lane_pairs']==4025*102400 and z['payload_basis_lane_pairs']==4025*102400*12
    assert opening['live_Q']==840 and opening['T']==0 and opening['ops']=={'Z_IF':840}
    for key in ('input_sha','output_sha','forward_ops','return_ops','forward_T','return_T'):
        assert z[key]==r[key],key
    assert z['scan_ops']['HMR']==z['scan_masks']==11*4025
    assert z['scan_ops']['CCX']==z['scan_T']==11*4025-379==43896
    assert z['total_T']==sum(z['parts'].values())==r['total_T']-1149==219924
    assert z['sign_lane_pairs']==r['sign_lane_pairs']-770*102400
    coord=data['coordinates']
    assert coord['binary_dimension']==49140 and coord['explicit_pivot_basis']==840
    assert coord['failed']==0 and coord['full_dense_trials']==64 and coord['closures']==z['closures']
    assert coord['classical_xors_each_way']==coord['residual_xors']+coord['pivot_xors']
    assert coord['extra_logical_classical_wires']==0
    model=read(ROOT.parent/'free_width_arch_23'/'RESULTS.json')['PROJECTED']['fixed_model']
    assert model['tracker_T']==104544
    ceilings={}
    for target in (300,290,285,280,275):
        limit=cert['charged_T']*target*1e9/cert['official_score']
        ceilings[str(target)]=dict(exclusive_mean_T=limit,room_for_entire_input_T=limit-z['total_T'],
            room_if_R23_fixed_tracker_T=limit-z['total_T']-model['tracker_T'])
    return dict(schema='free_width_arch_24/1',CERTIFIED=cert,
        VERIFIED=dict(cohorts=a['cohorts'],rows=a['rows'],physical=r,shortened=z,coordinates=coord,opening=opening,scan_reduction_T=1149,
            receipts={x:digest(f) for x,f in files.items()}),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
                       missing=['physical transformation from moments and inverse, jump controls and live workspace',
                                'full accounting, phase and official qualification'],
                       fixed_tracker_T=model['tracker_T'],budgets=ceilings,official_run=False,upload=False),
        replayed=items)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
