# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import zipfile,hashlib,sys,json
def digest(b):return hashlib.sha256(b).hexdigest()
def write(dest,files):
    with zipfile.ZipFile(dest,'w')as z:
        for path,x in sorted(files.items()):
            h=zipfile.ZipInfo(path,(2026,1,1,0,0,0))
            h.create_system=3; h.external_attr=(0o100755 if path.endswith('.sh')else 0o100644)<<16
            z.writestr(h,x,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
def release(tag):
    src=Path('src'+tag);A=tag=='A'
    name='guarded'if A else 'green'
    release=Path('release_guarded'if A else 'release_allgreen_b8');release.mkdir(exist_ok=True)
    kit={}
    if A:
        files='all38 alternate47 archive bisect_rank bounded chain chem discover finish guard kmb linear material narrow native pad planes pool prepare proof relation sieve solve143 stratified support38 symmetry synth triangular'.split()
        native='cuts subalgebra narrow relation pad finish solve_47_walsh discover_47_spaces bipolar rank_completion sieve'.split()
        extra=['provenance.json.upstream','residue.inc','tower.inc','exacttail.inc']
    else:
        files='bounded bank dictionary kmb linear native proof rank run stream'.split()
        native=['planes','cuts'];extra=[]
    for p in ([a+'.py'for a in files]+[a+'.cc'for a in native]+extra+[name+'.npz','LICENSE','certify.sh','official.sha256']+[f.name for f in src.glob('NOTICE*')]):
        kit[p]=(src/p).read_bytes()
    kit['refit.py']=Path('refit.py').read_text().replace("list(np.load('G.npz').values()) if Path('G.npz').exists() else reference_data()","reference_data()").encode()
    kit['rebuild.py']=Path('rebuild.py').read_bytes()
    if A:
        kit['prepare.py']=kit['prepare.py'].replace(b'10:424240,12:426235',b'10:424235,12:472101').replace(b'methods+scan(k,4)',b'methods')
        kit['archive.py']=kit['archive.py'].split(b'def write_zip')[0]
    else:
        kit['native.py']=kit['native.py'].replace(b"['planes','wide','cuts','one']",b"['planes','cuts']")
        kit['dictionary.py']=kit['dictionary.py'].split(b'@lru_cache')[0]
        kit['bank.py']=kit['bank.py'].split(b'def seed_space')[0]
    for path,b in kit.items():
        if path.endswith(('.py','.sh','.cc','.inc')):assert b'SPDX-License-Identifier: Apache-2.0'in b[:200],path
    kit['NOTICE']=(('''Wave 11 sequential FeMoCo compiler. December 2026.
The new compiler source and project changes are released under Apache-2.0.
The input data keep their existing terms. Google verifier code, Kickmix,
the competition integrals and the fixed shifts are not redistributed here.

Conceptual references include the host clarification in discussion 753092,
kirilltym on the invariant address-products interpretation, and goodpjw2008
on smoothed one-norm continuation followed by orthant-wise updates. The public
circuit lineage credits Syed Asad Ali as original builder. No code, circuit,
fitted coefficients or logs were imported from those notebooks. The supplied
numerical table and the local Wave 10 compiler have their own credits below.

Changes in this distribution include a new sequential lowering path, an
analytic numerical refit, proof by independent packet simulation, mutation
testing, deterministic packaging and verifier admission. The five-word
edition adapts the Wave 10 decomposition solvers and omits the prior gauge
simplification and shear. The six-word edition adds new sign planting,
joint basis exchange and paired-plus-singleton synthesis, using adapted
local binary algebra, plane enumeration and elimination routines.
The applicable inherited notices follow. Historical statements describe
those earlier distributions.

''').encode()+kit['NOTICE'])
    best=(src/'best.zip').read_bytes()
    with zipfile.ZipFile(src/'best.zip')as f:
        assert all(f.read(n)==(src/'best'/n).read_bytes() for n in f.namelist())
        expect=dict(input=digest(kit[name+'.npz']),weights=digest((src/(name+'.weights.npz')).read_bytes()),zip=digest(best),
                    members={p:digest(f.read(p))for p in f.namelist()})
    kit['expected.json']=json.dumps(expect,indent=2).encode()
    kit['README.md']=f"""# Sequential ANGLE compiler for {name}

Start in a fresh extraction on the tested Windows x64 environment, with CPU
support for AVX-512, native MinGW-w64 g++ 13.2.0, Python 3.13.7, NumPy 2.4.4
and SciPy 1.18.1. The reference package is read from the project directory
D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos.
DF_VERIFY may point to the same official package in another location.
Keep Python assertions enabled. Launch from PowerShell.

    python -B -u bounded.py rebuild.py

The process tree has an aggregate 2 GiB commit cap. No GPU is required.
The only numerical seed is {name}.npz ({expect['input']}). Every weight
update, decomposition, product, phase correction and output byte is
regenerated. The expected digests are checks only. The output is best.zip
({expect['zip']}). Optimizer trajectories are platform dependent.
The digest checks intentionally stop on numerical or toolchain drift.

The official replay runs in WSL Ubuntu on the supplied project layout.

    wsl.exe -d Ubuntu -- bash certify.sh --threads 2 best

The launcher pins two CPUs and library thread limits, caps virtual memory
at 3 GiB, verifies the official manifest, compares submitted bytes with
the proofs and runs three salts using default shot counts. Google's CLI
does not itself expose a thread flag. The original CLI is used unchanged.
Consult the accompanying METHOD.md and evidence.zip for measured results.
""".encode()
    write(release/'source.zip',kit)
    assert not any(n.endswith(('.kmb','.plan','.dll','.exe','.so')) or 'spaces.json'in n for n in kit)
    (release/'best.zip').write_bytes(best)
    with zipfile.ZipFile(release/'source.zip') as z:
        for path in z.namelist():
            dst=Path('clean'+tag,path)
            if dst.exists():assert dst.read_bytes()==z.read(path)
            else:z.extract(path,'clean'+tag)
    print(tag,digest((release/'source.zip').read_bytes()),expect['zip'])
if __name__=='__main__':release(sys.argv[1])
