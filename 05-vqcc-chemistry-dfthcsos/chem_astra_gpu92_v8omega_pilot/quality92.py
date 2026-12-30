# SPDX-License-Identifier: Apache-2.0
"""Final assertions against tables, proofs and generated report links."""
from report92 import *
import re,ast
from audit92 import trace
import numpy as np
def check():
    for src in W.glob('*.py'):
        ast.parse(src.read_text(encoding='utf-8-sig'),filename=str(src))
    md=(W/'RESULTS.md').read_text(encoding='utf8')
    links=re.findall(r'\]\(([^)]+)\)',md)
    for rel in links:
        assert rel=='SHA256SUMS.txt' or (W/rel).is_file(),rel
    data=read('RESULTS.json')
    audit=read('audit.json')
    assert read('schema_check.json')['sha256_discovery']==sha('discovery.json')
    assert read('schema_check.json')['validated'] and read('discovery.json')['discovery_id']=='D-CHEM-0028'
    assert data['certified_reference']['salts']==3
    assert {p['trial'] for p in data['pilot2']}=={p.name for p in (W/'prep').iterdir()}
    assert len(data['paired_controls'])==6 and len(data['best_by_setting'])==22
    assert len(data['pilot2'])==len(audit['records'])==75
    assert len([r for r in data['pilot2'] if r['stage']=='primary'])==34
    assert len([r for r in audit['records'] if r.get('matched_frozen_B14')])==6
    assert len([r for r in data['pilot2'] if r['passed'] and r['locks']==2])==0
    assert sum(x['passed'] for x in data['best_by_setting'])==3
    assert data['imported_two_lock_control']['passed'] and not data['promotion']
    assert all(r['CPU_peak_bytes']<=1.1*(1<<30) for r in data['pilot2'])
    rows=list(csv.DictReader((W/'trials.csv').open(encoding='utf-8')))
    for r in rows:
        rec=read(r['receipt'])
        if r['role']=='continuous warm start':rec=rec['continuous']
        if r['role']=='imported base':rec=rec['table']
        vals=get(rec)
        assert all(float(r[k])==v for k,v in vals.items())
        if r.get('archive'):
            assert sha(r['archive'])==r['sha256']
            assert str(grade(rec['official']))==r['passed']
    bg=read('independent_best.json')
    assert bg['metrics_equal_exactly'] and bg['sha256']==data['independent_best']['sha256']
    raw=read('raw_replays.json')
    assert len(raw['records'])==12 and all(z['metrics_equal_exactly'] for z in raw['records'])
    for z in raw['records']:assert sha(z['path'])==z['sha256']
    m=read('mixed/recovery.json')
    q=np.load(W/'mixed/table.npz')['angle_words']
    prev=np.load(W/data['strongest_local_terminal']['archive'])['angle_words']
    assert np.array_equal(q[:,65:70]^q[:,70:],prev[:,65:70]^prev[:,70:])
    assert trace(W/'mixed',q,m['proof'])==m['replay']
    assert m['replay']['ccx']==315 and not data['mixed_extension']['passed']
    for z in data['pilot2']:
        if 'full_ccx' in z:
            assert sum(z['all_loaders'])==z['full_ccx']
            assert z['lambda_eff']*z['Q']*(z['T_nl']+2*z['full_ccx'])==z['projected_score']
    assert (W/'gpu_final.csv').read_text().splitlines()[-1].split(',')[2].strip()=='0 MiB'
    out=dict(ok=True,ledger_rows=len(rows),markdown_links=len(links),pilot2_receipts=len(data['pilot2']),
             primary_runs=34,additional_mixed_receipts=1,matched_controls=6,raw_checks=len(raw['records']),
             fresh_two_lock_passes=0,local_terminal_sha256=data['strongest_local_terminal']['sha256'],
             observed_peak=peak_rss())
    save('quality.json',out)
    print(out)
if __name__=='__main__':check()
