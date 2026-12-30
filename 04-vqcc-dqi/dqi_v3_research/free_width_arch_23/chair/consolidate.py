# SPDX-License-Identifier: Apache-2.0
"""Verify the direct word program, the folded recurrent map and the separated gate tests."""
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
    cert=read(ROOT.parent/'free_width_arch_20'/'RESULTS.json')['CERTIFIED']
    assert cert['Q']==889 and cert['official_score']==306231705417.759
    docs,items=members()
    files={x:ROOT/'receipts'/(x+'.json') for x in ('projection','short','folded')}
    assert set(files.values())==set((ROOT/'receipts').glob('*.json'))
    data={}
    for tag,f in files.items():
        doc=read(f);p=doc['PROJECTED']
        assert not p['build'] and p['net_saving'] is p['new_score'] is p['full_Q'] is p['full_T'] is None
        data[tag]=doc['VERIFIED']
        assert data[tag]['rows']==103732 and data[tag]['word_boundary_bits']==852
    a,b,c=[data[k] for k in files]
    baseline=read(ROOT.parent/'free_width_arch_16'/'receipts'/'reciprocal.json')['VERIFIED']
    totals={}
    for name,v in a['cohorts'].items():
        w=b['cohorts'][name];u=c['cohorts'][name]
        assert v['rows']==w['rows']==u['rows']
        assert v['failed']==w['failed']==u['failed']==0
        assert v['hashes']==w['hashes']==u['hashes']
        assert v['hashes']['raw']==v['hashes']['restored']
        if name!='synthetic':
            ref=baseline['cohorts']['holdout' if name=='missed_draws' else name]
            for k in ('raw','FG','padding'):assert ref['hashes'][k]==u['hashes'][k]
        for side in ('forward','backward'):
            x,y,z=v[side],w[side],u[side]
            assert x['degree_reductions']-x['Euclid_calls']==y['degree_reductions']==z['degree_reductions']
            assert x['retained_pairs']>=y['retained_pairs']==z['retained_pairs']
            assert not y['other_row'] and not z.get('other_row',0)
            assert all(y[key]==z.get(key,0) for key in y)
        totals[name]=u['rows']
    assert sum(totals.values())==103732 and totals['weighted']==102400
    assert a['cohorts']['weighted']['forward']['leading_zero']==758
    assert all(c['cohorts']['synthetic']['forward']['jump_'+str(w)]>0 for w in range(3,36,2))
    assert b['synthetic']['distinct_degree_pairs']==665 and b['synthetic']['tests']==5320
    assert c['gate_inputs']==102400
    for tag,price in [('combined',99),('separate',168)]:
        k=c['representative'][tag]
        assert k['peak_Q']==72 and k['failed']==k['signs']==0
        assert k['forward_T']==k['return_T']==price and k['ops']['CCX']==price*2
    seen=baseline['weighted_points']
    assert seen['incidences']==3178965 and seen['failed']==0
    parity=read(ROOT.parent/'free_width_arch_19'/'receipts'/'parity.json')['VERIFIED']['physical']
    scan=sum(parity['ledger'][k]['T'] for k in ('compressed_product','phase','undo_compressed_product'))
    assert scan==215664 and parity['peak_Q']==1095
    # Deliberately omit the first two pairs per prefix, all data motion,
    # preparation of the multiplier, elimination of original rows, the
    # final division, jumps and every other cost. This is a fixed
    # implementation model, not a rank lower bound on all encodings.
    body=2*sum(max(i-2,0) for i in range(1,35))
    assert body==1056
    ceilings={}
    for target in (300,290,285):
        limit=cert['charged_T']*target*1e9/cert['official_score']
        ceilings[str(target)]=dict(exclusive_mean_T=limit,room_with_unchanged_readout_T=limit-scan,
            conditional_tracker_room_T=limit-scan-body*99)
    return dict(schema='free_width_arch_23/1',CERTIFIED=cert,
        VERIFIED=dict(cohorts=c['cohorts'],rows=103732,synthetic=b['synthetic'],word_boundary_bits=852,
            isolated_gates=c['representative'],representative_cases=c['gate_inputs'],
            weighted_direct=data['projection']['cohorts']['weighted'],readout_port_previous_word_checks=seen,
            receipts={x:digest(f) for x,f in files.items()}),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
                       missing=['coherent execution, temporary storage and full arithmetic','complete phase and qualification'],
                       fixed_model=dict(pairs_paid=body,tracker_T=body*99,R19_readout_T=scan,partial_T=body*99+scan,
                           assumption='35 simple steps, unchanged scan price, assumed total peak 889, two free pairs per prefix in both directions.'),
                       budgets=ceilings,official_run=False,upload=False),
        replayed=items)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
