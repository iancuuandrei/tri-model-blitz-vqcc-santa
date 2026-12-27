# SPDX-License-Identifier: Apache-2.0
"""Package this study with a positive allowlist. No circuit, native library or assembly program is shipped."""
import io,sys,json,zipfile,hashlib,os
from pathlib import Path
w=Path(__file__).resolve().parent
os.chdir(w)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,z):Path(p).write_text(json.dumps(z,indent=2))
def put(name,paths):
    with zipfile.ZipFile(name,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(paths):
            assert not p.is_absolute() and '..' not in p.parts
            assert p.suffix.lower() not in ('.kmx','.kmb','.pdb','.dll','.so','.exe','.bin','.zip','.npz')
            x=p.read_bytes()
            assert not x.startswith(bytes.fromhex('d750c7d5c329d326e3cc9f6834f2b8bf'))
            rec=zipfile.ZipInfo(p.as_posix(),(2026,12,26,0,0,0));rec.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(rec,x)
    with zipfile.ZipFile(name) as z:
        assert not z.testzip()
        assert {p.as_posix() for p in paths}==set(z.namelist())
        assert all(hashlib.sha256(z.read(p.as_posix())).hexdigest()==sha(p) for p in paths)
    print(name,len(paths),sha(name))
d=w.parent/'dqi_neon_elliptic_sub300b/v1_certified_310.896b'
d2=w.parent/'dqi_neon_infotheory_adaptive/wave2'
root=w.parents[2]
repos=root/'00-alphaevolve-arena/research/sota_repos'
inputs=[d/'dqi_wave3_v1_q889.resources.json',*(d/'receipts').glob('*.json'),
 d2/'qv2_neon_wave2_q889.build_report.json',d2/'official_verify_wave2_default.json',
 root/'04-google-quantum-vqcc/data/official/verifiers/dqi/verify_submission_dqi.py',
 repos.parent/'kaggle_public_sota/vqcc_qcc-33-795-open-challenge-falsification-ledger.md',
 repos/'google-vqcc-compilers/src/dqi_compiler.py',repos/'manwithacat-voodoo/build/build_dqi.sh',
 repos/'acceleratorer-vqcc/src/dqi/qv2_m4/kit/repo/src/dqi_end/confluent_model.py',
 repos/'jakedamico-vqcc/docs/dqi/headroom.md',repos/'shreyansh-vqcc/competition/decoder_cache.py']
if all(x.is_file() for x in inputs):
    evidence={p.relative_to(root).as_posix():sha(p) for p in sorted(inputs)}
    receipts=[]
    for cnt in range(3):
        data=json.loads((d/'receipts'/('engine-%d.json'%cnt)).read_text())
        receipts.append({k:data[k] for k in ('salt','toffoli_count','value_errors','phase_errors','verified_shots','score','circuit_sha256')})
    save('provenance.json',{'inputs':evidence,'previous_engine_draws':receipts})
base=set(map(Path,['LICENSE','NOTICE','README.md','METHOD.md','SOURCES.md','provenance.json','width.html']))
src=base | {p for p in Path('.').iterdir() if p.suffix in ('.cpp','.py','.ps1','.rs')} | {p for p in Path('vendor').iterdir() if p.is_file()}
evid=base | set(map(Path,['width_proof.json','batch.json','scalar_bounds.json','leaf_bounds.json','untagged.json','wave2.json','wave3.json','charged.json','fft_audit.txt','jet_audit.txt','results.json'])) |set(Path('.').glob('*.csv'))
if Path('rebuild_check.json').exists():evid.add(Path('rebuild_check.json'))
put('source.zip',src)
put('evidence.zip',evid)
out=[Path(x) for x in ['source.zip','evidence.zip','README.md','METHOD.md','SOURCES.md','results.json','stage_cost.csv','provenance.json']]
Path('SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p}\n' for p in out))