# SPDX-License-Identifier: Apache-2.0
"""Post-build checks for the Astra 134 certification folder. Run with python -I -B."""
from pathlib import Path
import hashlib,io,zipfile,json,os,re,sys,ast
from decimal import Decimal
from statistics import pstdev
os.environ['CUDA_VISIBLE_DEVICES']=''
root=Path(__file__).resolve().parent
os.chdir(root)
log=Path("verify_logs")
src=Path("src")
release=Path("release")
def h(blob):return hashlib.sha256(blob).hexdigest()
def sha(path):return h(path.read_bytes())
def read(name):return json.loads((log/(name+'.json')).read_bytes())
def verify():
    assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
    pre=read('preflight')
    a=read('independent_zip_audit')
    n=read('native_faults')
    b=read('build')
    m=b['manifest']
    pins=pre['checked']
    assert all(x['status']=='PASS' for x in (a,pre,n,b))
    sys.path.insert(0,str(src.resolve()))
    import audit_zip134 as audit
    costs=[279,270,270,270,225,225,270,225,225,270,176,270,176,270,176]
    assert [r['ccx'] for r in b['loaders']]==costs and sum(costs)==3597
    assert a['total_ccx']==m['ccx_per_pass']==sum(costs)
    assert a['total_gates']==m['ops_per_pass']==796642 and a['total_hmr']==m['hmr_per_pass']==2022
    assert a['mutations_rejected']==315 and a['extra_tail_faults_rejected']==30
    assert a['forward']==a['reverse']==22095 and a['max_qubits']==128
    assert a['phase_residuals']==a['selection_errors']==a['scratch_leaks']==a['total_z_pow']==a['word_errors']==0
    assert n['native_faults_rejected']==len(n['faults'])==30 and n['clean_ccx_both']==7194
    assert {(f['k'],f['address'],f['fault']) for f in n['faults']}=={(k,1472,f) for k in range(15) for f in ('selection','phase')}
    assert n['submission_sha256']==a['submission_sha256']==m['submission_sha256']==pre['submission_sha256']
    with zipfile.ZipFile('source.zip') as s,zipfile.ZipFile(release/'best.zip') as z:
        assert len(z.namelist())==19 and z.testzip() is None and s.testzip() is None
        assert set(s.namelist())=={f.relative_to(src).as_posix() for f in src.rglob('*') if f.is_file()}
        assert len(s.namelist())==len(set(s.namelist()))
        assert all(s.read(f)==(src/f).read_bytes() for f in s.namelist())
        assert all(f.endswith(('.md','.cpp','.sh','.py','.json','.sha256')) or f in {'LICENSE','NOTICE','inputs/lower.npz'} for f in s.namelist())
        for f in s.namelist():
            if f.endswith('.py'):ast.parse(s.read(f),f)
        assert s.read('REPRODUCE.md')==Path('REPRODUCE.md').read_bytes()
        assert {f:h(z.read(f)) for f in z.namelist()}==m['sha256']==a['member_sha256']
        assert all(z.read(f)==(release/f).read_bytes() for f in z.namelist())
        assert z.read('submission.npz')==s.read('inputs/lower.npz')
        assert h(z.read('submission.npz'))==pins['#129/exports/lower.npz']
        with zipfile.ZipFile(io.BytesIO(z.read('submission.npz'))) as nz:
            assert len(nz.namelist())==8 and nz.testzip() is None
            assert {f:h(nz.read(f)) for f in nz.namelist()}==a['npy_payload_sha256']==pre['inner_npy']
            assert nz.read('tree_edges.npy')==z.read('tree_edges.npy')
        for k,r in enumerate(a['per_loader']):
            fn=f'angle_k_{k}.kmb'
            assert r['k']==k and r['sha256']==pins['#131/'+fn]==n['loader_sha256'][fn]==h(z.read(fn))
            assert r['ccx']==costs[k] and r['nq']<=128 and r['z_pow']==0 and 'CCZ' not in r['counts']
            assert r['mutations_rejected']==len(r['details'])==21 and all(d['detected'] for d in r['details'])
        # B0 strict XOR. A word dependency may enter only linear gates.
        # All 35 incoming symbols must pass through unchanged, with none
        # in the address, scratch, measured function or phase corrections.
        nq,_,ops=audit.parse(z.read('angle_k_0.kmb'))
        initial=[0]*11+[1<<i for i in range(35)]+[0]*(nq-46)
        dep=initial.copy()
        for op,*v in ops:
            if op=='CX':dep[v[1]]^=dep[v[0]]
            elif op in ('CCX','CZ'):assert not (dep[v[0]]|dep[v[1]])
            elif op in ('HMR','Z'):assert not dep[v[0]]
            else:assert op in ('X','NEG')
        assert dep==initial
    if '--build-only' in sys.argv:return
    c=read('clean_rebuild')
    u=read('summary')
    assert c['status']==u['status']=='PASS' and c['source_zip_self_reproduced'] and c['zip_byte_identical']
    assert c['source_zip_sha256']==u['source_zip_sha256']==sha(Path('source.zip'))
    assert c['rebuilt_zip_sha256']==a['zip_sha256']==u['best_zip_sha256']==sha(release/'best.zip')
    assert len(c['members'])==20 and all(x['identical'] and x['reference']==x['rebuild'] for x in c['members'].values())
    assert c['byte_identical_members']==19 and c['temporary_directory_removed'] and c['isolated_python']
    assert c['build']['manifest']==b['manifest'] and u['per_loader']==costs
    assert (log/'before.sha256').read_bytes()==(log/'after.sha256').read_bytes()
    snapshot=[line.split('  ',1) for line in (log/'before.sha256').read_text().splitlines()]
    assert len(snapshot)==29
    for digest,path in snapshot:
        if path.startswith('/'):assert pins['dfthcsos/'+path.split('/dfthcsos/')[1]]==digest
        else:assert digest==sha(release/path)
    assert len(u['runs'])==u['salts_passed']==3 and u['verified_shots']==282816
    assert len({r['seed_hex'] for r in u['runs']})==3 and len({r['salt'] for r in u['runs']})==3
    assert pstdev(r['score'] for r in u['runs'])==pstdev(r['ccx_per_pass'] for r in u['runs'])==0
    for i,r in enumerate(u['runs']):
        tag=f'salt{i}'
        d=read(tag)
        assert d==read('salt0') and d['status']=='PASS' and 'error' not in d and r['exit_code']==0
        assert r['json_sha256']==sha(log/(tag+'.json')) and r['time_log_sha256']==sha(log/(tag+'.time.txt'))
        assert r['stderr_sha256']==sha(log/(tag+'.stderr.txt')) and r['stderr_bytes']==0
        assert r['verified_shots']==d['verified_shots']==94272 and r['reported_errors']==0
        assert d['submission_sha256']==a['submission_sha256']
        assert d['num_ops']==a['total_gates'] and r['ccx_per_pass']==d['resources']['angles_toffoli_per_pass']==3597
        assert r['qubits']==d['num_qubits']==405 and d['toffoli_count']==13633
        assert d['score']==u['score']==d['lambda_eff']*13633*405 and round(d['score'],2)==259119820.10
        assert 0<d['metrics']['error_2']<0.020 and d['metrics']['error_1']<0.020
        seed=d['submission_sha256']
        assert r['seed_hex']==(h((seed+r['salt']).encode()) if r['salt'] else seed)
        timed=(log/(tag+'.time.txt')).read_text()
        assert 'Exit status: 0' in timed and int(re.search(r'Maximum resident set size \(kbytes\): (\d+)',timed)[1])==r['rss_kib']<=983040
        assert 'oom_kill 0' in (log/(tag+'.cgroup.txt')).read_text()
    assert u['peak_rss_kib']==max(r['rss_kib'] for r in u['runs'])
    assert Decimal(str(pre['baseline100']))-Decimal(str(u['score']))==Decimal(u['score_savings_vs_100'])
    print('PASS 3 independent seeds, 29 unchanged snapshot entries, 19 identical members and ZIP.')
if __name__=='__main__':
    verify()
    print('PASS 15 pinned loaders, B0 strict XOR, symbolic and native fault receipts, source and all arrays.')

