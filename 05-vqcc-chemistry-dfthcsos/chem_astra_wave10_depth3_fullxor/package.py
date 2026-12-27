# SPDX-License-Identifier: Apache-2.0
"""Package source snapshots and check clean builds against the emitted archives."""
import os,subprocess,sys,zipfile,json,hashlib,shutil
from pathlib import Path
dist={'A':Path('release_allgreen_b8'),'B':Path('release_guarded_fullxor')}
inputfile={'A':'input.npz','B':'guarded.npz'}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pack(dst,m):
    with zipfile.ZipFile(dst,'w')as z:
        for name,value in sorted(m.items()):
            zi=zipfile.ZipInfo(name,(2026,12,26,0,0,0));zi.create_system=3;zi.external_attr=0o100644<<16
            z.writestr(zi,value,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with zipfile.ZipFile(dst)as z:
        assert len(z.infolist())==len(m) and z.testzip() is None
        assert all(z.read(n)==v for n,v in m.items())
def source(d):
    p=Path('nonlinear8' if d=='A' else 'nonlinear');dst=dist[d];dst.mkdir(exist_ok=True)
    if d=='A':
        scripts='algebra bank build compile dictionary kmb linear native prove rank wave split344'
        cc='cuts narrow planes subalgebra wide'
        names='planes cuts wide narrow'
        script='build.py'
        origin="The numerical input is submission.npz from the local #37 certified archive, renamed input.npz. Its raw FCIDUMP provenance comes from #37. No upstream circuit or training run is required. The dual generator, bank solver, codec and proof derive from #37. The five-bit algebra and restricted initial solver also adapt #28 subalgebra.cc and narrow.cc."
    else:
        scripts='all38 alternate47 archive auditdual bisect_rank chain checkmutations chem defect discover emit finish freeze keeper kmb lift38 linear material morecache narrow native pad planes pool realize relation release sieve solve143 sparse_lift stratified support38 symmetry synth triangular'
        cc='bipolar cuts discover_47_spaces finish keeper narrow pad rank_completion relation sieve solve_47_walsh subalgebra wide38'
        names=cc
        script='release.py'
        origin='The numerical input is the original guarded.npz control from #28. Its numerical ancestry is external. The four/seven and three/eight solvers, sign gauge, serializers and proof interpreters adapt #28. No externally calibrated subspace or circuit is used.'
    filelist=[inputfile[d],'LICENSE','certify.sh','official.sha256','residue.inc',*([ 'exacttail.inc','tower.inc','provenance.json.upstream'] if d=='B' else [])]
    filelist+=[n+'.py' for n in scripts.split()]+[n+'.cc'for n in cc.split()]
    filelist+=[f.name for f in p.glob('NOTICE*')if f.name!='NOTICE']
    m={n:(p/n).read_bytes() for n in filelist}
    if d=='A':
        s=m['rank.py'].decode()
        m['rank.py']=(s.split('def canonical')[0].replace('Tree sign gauge plus parity projection for low-order angle bits.','Pack columns and recover independent XOR fans.')+'def deltas'+s.split('def deltas')[1]).encode()
    if d=='B':
        m['native.py']=m['native.py'].replace(b'ThreadPoolExecutor(2)',b'ThreadPoolExecutor(1)')
        m['all38.py']=m['all38.py'].replace(b'ThreadPoolExecutor(3)',b'ThreadPoolExecutor(1)')
    m['readback.py']=Path('readback.py').read_bytes()
    m['dimensions.py']=Path('dimensions.py').read_bytes()
    m['NOTICE']=(f"""Full-XOR tensor network compiler. December 2026.
Released under Apache-2.0. See LICENSE. Modified sources include three-factor
synthesis, nonlinear address changes, constrained projections, sparse completion, scheduling, CPU-only
drivers and packaging. This archive contains the numerical input identified
in README.md. Historical descriptions below apply to earlier distributions.
{origin}

""").encode()+(p/'NOTICE').read_bytes()
    if d=='A':m['NOTICE.28.source']=Path('B/NOTICE').read_bytes()+b'\n'+Path('B/NOTICE.upstream').read_bytes()
    s=Path('B/bounded.py').read_text().replace('per-process cap','aggregate commit cap').replace('info.limits.Flags=0x100;info.limit=2**31','info.limits.Flags=0x300;info.limit=2**31;info.joblimit=2**31').replace('peak_process_commit=int(info.peak),','peak_process_commit=int(info.peak),peak_job_commit=int(info.jobpeak),').replace('assert 0<info.peak<=info.limit','assert 0<info.peak<=info.jobpeak<=info.limit')
    m['bounded.py']=s.encode()
    m['rebuild.py']=f"""# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import os,json,hashlib,sys,subprocess
assert __debug__ and Path.cwd()==Path(__file__).resolve().parent
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',TMP=os.getcwd(),TEMP=os.getcwd())
def run(*args):
    subprocess.run([sys.executable,'-B','-u',*args],check=True)
run('native.py',*'{names}'.split())
run('{script}')
hashes={{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('release').iterdir()}}
hashes['release.zip']=hashlib.sha256(Path('release.zip').read_bytes()).hexdigest()
assert hashes==json.loads(Path('expected.json').read_text())
print('Byte-identical archive and members',hashes['release.zip'],flush=True)
""".encode()
    hashes={x.name:sha(x)for x in (p/'release').iterdir()}
    hashes['release.zip']=sha(p/'release.zip')
    m['expected.json']=json.dumps(hashes,indent=2,sort_keys=True).encode()
    m['README.md']=f"""# Three-factor Full-XOR compiler, target {d}

{origin}

The only numerical input is {inputfile[d]} with SHA-256 {sha(p/inputfile[d])}.
The compiler keeps the numerical weights, tree, address order and batch size fixed.
All plans are generated locally. The expected digest manifest is read only after synthesis.
Use a fresh extraction on Windows x64 with CPython 3.13.7, NumPy 2.4.4 and MinGW-w64
GCC 13.2.0 in PATH, on a machine with AVX-512 and VPOPCNTDQ. Keep assertions active.

    python -B -u bounded.py rebuild.py

The output is release.zip. The driver checks every member, the entire archive
and the symbolic proofs. The Windows job limits total committed memory to 2 GiB.
The native code is single threaded. No GPU is needed. The official replay is
separate and uses the project's original WSL verifier and .venv, with a 3 GiB
address-space ceiling. The shell consumes the thread option because Google's
argument parser provides no worker-count option.

    wsl.exe -d Ubuntu -- bash certify.sh --threads 2 release

The working tree must be visible to WSL. Run from the extracted source directory.
Use the provided version of the challenge data and verifier identified by official.sha256.
Two optional diagnostics can run after a complete build.

    python -B readback.py release.zip readback.json
    python -B dimensions.py

The readback independently evaluates KMB packets on every valid address. The dimension test
uses original-coordinate complete rows, irrespective of internal address changes.
No online service is used. See the accompanying METHOD.md and evidence.zip for results.
""".encode()
    for n,v in m.items():
        assert not n.endswith(('.kmb','.plan','.dll','.exe','.so')) and n!='spaces.json'
        if n.endswith(('.cc','.inc','.py','.sh')):
            assert b'SPDX-License-Identifier: Apache-2.0' in v[:200],n
    pack(dst/'source.zip',m)
    shutil.copyfile(p/'release.zip',dst/'best.zip')
    print(d,len(m),sha(dst/'source.zip'),sha(dst/'best.zip'),flush=True)
def rebuild(d):
    dst=dist[d]
    check=Path('identical_'+d)
    check.mkdir()
    with zipfile.ZipFile(dst/'source.zip') as f:f.extractall(check)
    with (check/'rebuild.log').open('wb') as log:
        subprocess.run([sys.executable,'-B','-u','bounded.py','rebuild.py'],cwd=check,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert (check/'release.zip').read_bytes()==(dst/'best.zip').read_bytes()
    with zipfile.ZipFile(dst/'best.zip')as f,zipfile.ZipFile(check/'release.zip')as z:
        assert len(f.namelist())==(14 if d=='A' else 16)
        members={}
        for n in f.namelist():
            assert z.read(n)==f.read(n)==(check/'release'/Path(n).name).read_bytes()
            members[n]=hashlib.sha256(f.read(n)).hexdigest()
    report=dict(source=sha(dst/'source.zip'),archive=sha(dst/'best.zip'),rebuilt=sha(check/'release.zip'),
                matched=len(members),members=members)
    (check/'compare.json').write_text(json.dumps(report,indent=2))
    print(d,'replay confirmed',report['archive'],flush=True)
if __name__=='__main__':
    for d in sys.argv[2:]:globals()[sys.argv[1]](d)
