# SPDX-License-Identifier: Apache-2.0
"""Build a single measured ledger. Separate point and guarded/control runs."""
from pathlib import Path
import json,hashlib,zipfile,re
from validate_artifacts import audit,get,sha
def summarize():
    rows=[];stats={}
    for s in Path('mixed/erase.log').read_text(encoding='utf-8-sig').splitlines():
        p=re.match(r'(\d+) best (\d+) shuffles (\d+) trials (\d+) proved (\d+)',s)
        if p:
            k,best,total,checks,proved=map(int,p.groups())
            stats[k]=dict(orders=total,filter_survivors=checks,complete=proved,update_cost=best)
    assert len(stats)==10 and sum(v['orders']for v in stats.values())==1000000
    for k in sorted(stats):
        a=get(f'mixed/point{k}.json')
        b=get(f'mixed/compiled/stat{k}.json')
        c=get(f'lab/cover{k}.json')
        rows.append(dict(k=k,pure=a['pure'],mixed=a['mixed'],point_projection=a['projection'],
            labels=a['labels'],offpoint=a['pre'],residual=[x['residual'] for x in a['fit']],
            point=b['cost'],sat_model_used=bool(b['sat']),sat_rejected=b['rejected'],**stats[k],
            selected_seed=c['seed'],selected_groups=c['groups'],selected_ccx=79+len(c['terms'])))
    assert sum(x['selected_ccx'] for x in rows)==2249
    p=get('pointproof.proof.json')
    assert sum(x['point'] for x in rows)+1217==p['ccx_per_pass']
    s=dict(point_construction=rows,point_ccx=sum(x['point']for x in rows),
           terminal_checks=sum(x['filter_survivors']for x in rows),terminal_complete=sum(x['complete']for x in rows),
           sat_changes=sum(x['sat_model_used']for x in rows),sat_rejected=sum(x['sat_rejected']for x in rows))
    Path('study.json').write_text(json.dumps(s,indent=2)+'\n')
    print({k:v for k,v in s.items() if k!='point_construction'})
    with zipfile.ZipFile('source.zip') as archive:
        assert archive.testzip()==None
        members={x:hashlib.sha256(archive.read(x)).hexdigest()for x in archive.namelist()}
        assert not any(x.endswith(('.kmb','.plan','.dll','.exe','.so','.npy')) or 'spaces.json' in x for x in members)
        assert all(sha(Path('replay-final')/x)==h for x,h in members.items())
        Path('source-audit.json').write_text(json.dumps(dict(sha256=sha('source.zip'),members=members,all_clean_files_match=True),indent=2)+'\n')
    if not Path('final.receipt.json').is_file():return
    assert sha('final/submission.npz')==sha('replay-final/rebuilt/submission.npz')
    audit('final')
    data=get('RESULTS.json')
    assert data['ccx_per_pass']==3466 and data['ccx47']==2249 and data['ccx38']==1217
    rec=get('final.receipt.json')
    rebuild=get('replay-final/rebuild.json')
    assert rebuild['matched_members']==16 and rebuild['files']==rec['sha256']
    with zipfile.ZipFile('final.zip') as z:
        assert all(z.read('dfthcsos/'+name)==(Path('replay-final/rebuilt')/name).read_bytes() for name in rec['sha256'])
    rss=int(re.search(r'MaxRSS KiB (\d+)',Path('final.verify.log').read_text()).group(1))
    data.update(verified_max_rss_kib=rss,source_sha256=sha('source.zip'),byte_identical_members=16,
        matching_zip=sha('replay-final/rebuilt.zip')==sha('final.zip'),point_ccx=s['point_ccx'],
        official_sha256=rec['official_verifier_sha256'],canonical_sha256=rec['canonical_sha256'])
    Path('RESULTS.json').write_text(json.dumps(data,indent=2)+'\n')
    paths='''RESULTS.json study.json source-audit.json final.receipt.json final.proof.json final.avx.json
    final.default.json final.fe76-source-xor-a.json final.fe76-source-xor-b.json final.emit.log final.verify.log
    final.negative.log exhaustive-negative.json official-inputs.json provenance.json reguard.log lab.log lab38.log lab/counts.json
    pointproof.proof.json pointproof.avx.json rawproof.proof.json rawproof.avx.json fresh.json
    replay-final/rebuild.json replay-final/rebuilt.avx.json replay-final/rebuild.log
    mixed/erase.log sat.log mixed.log k0_probes.json k0.log rank_tests.json rank_tests.log
    admitted.receipt.json admitted.negative.json admitted.avx.json admitted.results.json admitted.verify.log
    final.proof_inputs/binding.json ledger.py'''.split()
    with zipfile.ZipFile('evidence.zip','w',zipfile.ZIP_DEFLATED)as z:
        for x in paths:z.write(x)
    paths=['final.zip','source.zip','evidence.zip','RESULTS.json','study.json']
    Path('SHA256SUMS.txt').write_text(''.join(f'{sha(x)}  {x}\n' for x in paths))
if __name__=='__main__':summarize()
