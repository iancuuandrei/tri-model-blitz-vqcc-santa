# SPDX-License-Identifier: Apache-2.0
"""Validate the three local #76 port studies using independent replays."""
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
    src=docs['neon_stream']['verified'];a=docs['max_interlock'];b=docs['max_sweeps']
    assert src['total_lanes']==102670 and src['weighted']==102400
    cases=src['circuits'];assert len(cases)==5
    for r in cases.values():
        assert r['both_passes_T']==2*r['forward_T']
        assert r['delta_vs_76_both_passes_T']==r['both_passes_T']-r['baseline_76_both_passes_T']
        assert r['value_errors']==r['phase_errors']==r['reversal_errors']==r['scratch_errors']==0
    assert min(r['delta_vs_76_both_passes_T'] for r in cases.values() if r['L']>4 and r['peak_Q']<=889)==2584
    assert sum(a['samples'].values())==102926 and a['checked_old_head_signs']==48*102926
    assert a['candidate_static_T']-a['baseline_static_T']==a['cost_delta_T']==72
    assert a['local_peak_Q']==889 and a['bound_caps_T']['sweep_margin_T']==1464
    c=b['certificate']
    assert c['words']==c['rational_C']+c['rational_E']+c['extension_halves']+c['border']==185
    assert (c['rational_C']+c['rational_E'])*84-5376==b['replacement_ceiling_T']==5964
    hits=b['tests'];assert sum(k['rows'] for k in hits.values())==103078
    assert hits['directed']['inherited_singular']==584 and all(x['errors']==0 for x in hits.values())
    assert sum(k['formal_signs'] for k in hits.values())==2267716
    return dict(schema='free_width_arch_21/1',CERTIFIED=cert,
        VERIFIED=dict(extraction=src['circuits'],synthesis_port=a,scan=b),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
                       missing=['No joint reduction on the matched #76 ports tested.'],official_run=False,upload=False),
        replayed=items)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
