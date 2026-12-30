from pathlib import Path
import numpy as np, json, re, hashlib, ast
r=json.loads(Path('results.json').read_text(encoding='utf8'))
assert len(r['angle_replays'])==19 and r['pass_names']==['dense15']
assert r['resources']['worker_gone'] and r['release_observation_mib']==0
assert not list(Path.cwd().rglob('best.zip'))
assert not r['unreplayed_tables'] and not r['pending_gpu']
for fam in ('diagnostic_dense15','diagnostic_P7'):
    d=r[fam]
    assert len(d['compiled']['family']['loaders'])==15
    for v in d['compiled']['family']['loaders']:
        p=r['kickmix_pairs'][v['name']]['verified']
        assert p['mutations_rejected']>=11 and p['shots_per_addr_per_dir']==64 and p['sha256']==v['sha']
        assert p['qubits']<=128 and sum(p[k] for k in ('selection_errors','word_errors','phase_errors','scratch_errors','z_pow'))==0
    print(fam,d['windows']['status'],d['native']['native_faults_rejected'],sum(r['kickmix_pairs'][v['name']]['verified']['mutations_rejected'] for v in d['compiled']['family']['loaders']))
for k,v in r['lock_state'].items():
    assert v['stage']==v['total']
    with np.load(Path('work')/(k+'.npz')) as z:
        assert not z['active'].any() and np.abs(z['theta']*64/np.pi-np.rint(z['theta']*64/np.pi)).max()<1e-10
    q=np.load(Path('work')/(k+'_h2.npz'))['q']
    assert np.array_equal(q,np.load(Path('checks')/(k+'.npz'))['angle_words'][76:])
links=re.findall(r'\]\(([^)]+)\)',Path('RESULTS.md').read_text(encoding='utf8'))
assert all(Path(s).is_file() for s in links)
print('links checked',len(links))
for p in Path('.').rglob('*.py'):
    ast.parse(p.read_text(encoding='utf-8-sig'))
print('PASS',r['windows_score'],r['score_gap_vs_149'])
