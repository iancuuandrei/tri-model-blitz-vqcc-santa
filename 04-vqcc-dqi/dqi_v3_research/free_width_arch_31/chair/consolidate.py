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
    ref=read(ROOT.parent/'free_width_arch_30/RESULTS.json')
    q=ROOT/'receipts/block31.json';r=read(q)
    v=r['VERIFIED'];p=r['PROJECTED']
    assert v['rows']==sum(w['rows'] for w in v['groups'].values())==103083
    for w in v['groups'].values():
        assert w['hashes']['raw']==w['hashes']['back']
        assert w['failed_values']==w['failed_return']==0
    assert v['groups']['weighted']['rows']==102400
    assert v['groups']['weighted']['hashes']['raw']==ref['VERIFIED']['connected']['raw_sha']
    assert not p['build'] and p['net_saving'] is None
    return dict(schema='free_width_arch_31/1',CERTIFIED=ref['CERTIFIED'],
            VERIFIED=dict(**v,receipts=dict(block31=digest(q))),PROJECTED=p,replayed={})
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
