# SPDX-License-Identifier: Apache-2.0
"""Source and report audit. No circuit is read by this tool."""
import hashlib, ast, json, pathlib, sys
from pathlib import Path
src=Path(sys.argv[1])
def digest(b):return hashlib.sha256(b).hexdigest()
files={}
def read(root):
    bundle={}
    for path in sorted(root.rglob('*')):
        if path.is_file():
            assert path.suffix in ('.md','.py','.log','.json'),path
            blob=path.read_bytes()
            info=dict(size=len(blob),sha256=digest(blob))
            t=blob.decode('utf-8')
            if path.suffix=='.py':
                info['functions']=[f.name for f in ast.walk(ast.parse(t)) if isinstance(f,ast.FunctionDef)]
            if path.suffix in ('.log','.json'):
                t=json.loads(t)
            bundle[path.name]=t
            files[str(path.relative_to(src))]=info
    return bundle
chem=read(src/'src/chemistry')
base=json.load(open('inherited/best.proof.json'))
table=[dict(loader=i,astra=row['ccx']) for i,row in enumerate(base['loaders'])]
metrics={}
last=None
for n in range(226,230):
    d=read(src/f'experiments/exp-f{n}')
    a=d['manifest.json']; p=d['package.json']['members']
    c=d['checks.json']; v=d['verifier.log']; u=d['results.json']
    assert a['all_checks_pass'] and all(a['checks'].values())
    assert len(p)==len(a['members'])==18
    for m in a['members']:
        assert m['sha256']==m['expected_sha256']==p[m['name']]['expected_sha256']==m['source_sha256']
    assert u['hashes']['dfthcsos']==v['submission_sha256'] and v['status']=='PASS'
    assert u['hashes']['invsqrt']==d['upstream_inverse.json']['circuit_sha256']==p['invsqrt.kmb']['expected_sha256']
    assert 'verifier.log' in d['receipt.json']['reports']['dfthcsos']
    assert u['zip_sha256']==a['zip_sha256']
    tot=sum(t['ccx'] for t in c)
    assert tot==v['resources']['angles_toffoli_per_pass']
    assert all(t['width']<=128 and t['disagreements']==0 for t in c)
    assert all(t['addresses']==1219 and t['symbolic_word_bits']==35 for t in d['proofs.json'])
    for i,r in enumerate(c):
        assert r['loader']==i; table[i]['f'+str(n)]=r['ccx']
        if last:
            key=f'dfthcsos/angle_k_{i}.kmb'
            assert (p[key]['expected_sha256']==last[key]['expected_sha256'])==(r['ccx']==table[i]['f'+str(n-1)])
    for desc in d.get('plans.json',[]):
        k=desc['loader']; assert min(desc['baseline'],desc['estimate'])==c[k]['ccx']
        assert desc['estimate']==82+sum(desc['groups'])+desc['transitions']
        if n==229:table[k].update(desc)
    metrics[n]={k:v[k] for k in ('lambda_eff','num_qubits','num_ops','score','reaction_depth','verified_shots','metrics')}
    metrics[n].update(cost=tot,submitted=d.get('submission.json'))
    last=p
    print(n,tot,metrics[n]['score'])
for row in table:row['saved']=row['astra']-row['f229']
print('Saved by 4|7',sum(r['saved'] for r in table if 'groups' in r),'3|8',sum(r['saved'] for r in table if 'groups' not in r))
print('files',len(files))
Path('audit.json').write_text(json.dumps(dict(metrics=metrics,loaders=table,files=files),indent=2)+'\n')
