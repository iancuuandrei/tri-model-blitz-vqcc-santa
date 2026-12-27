# SPDX-License-Identifier: Apache-2.0
"""Package the source inputs only. Never traverse the mounted data directory."""
from pathlib import Path
import hashlib,io,zipfile,sys,json
root=Path(__file__).resolve().parent
kit=Path('04-google-quantum-vqcc/sota_strike/dqi_astra_313b_to_sub295b')
source=root/'src'
home=source/kit
seed=root.parent/'dqi_astra_313b_to_sub295b/source.zip'
assert hashlib.sha256(seed.read_bytes()).hexdigest()=='fc315e385b3f274b6adab2d18ca77c57f42a796d9b198a6a6321044c55f8915e'
with zipfile.ZipFile(seed) as z:
    keep=[Path(k) for k in z.namelist() if not k.startswith(kit.as_posix()+'/') and not k.endswith('/')]
    keep.extend(Path(k) for k in z.namelist() if k.startswith(kit.as_posix()+'/notices/') and not k.endswith('/'))
own="""LICENSE NOTICE env.sh scope.sh compile.sh prepare.py bootstrap.py coupled.py
fourway.py rr_wave.py test_wave.py halves.py regress.py converter.py phase_lift.py
phase6.py mode_scan.py fusion_core.py scalar_events.py source_cache.py
instrumentation.py symmetry.py inverse19.py neon_kernels.py gf64_layout.json
tower_terms.json post.py lower_exact.py scan.cpp measure.py validate.py meter.py
specialize.py receipts/fixtures.json receipts/extra_inputs.json receipts/prior_locators.json""".split()
keep.extend(kit/name for name in own)
files={k.as_posix():(source/k).read_bytes() for k in keep}
files.update({'README.md':(root/'SOURCE.md').read_bytes(),'run.sh':(root/'run.sh').read_bytes(),
              'LICENSE':(home/'LICENSE').read_bytes(),'NOTICE':(home/'NOTICE').read_bytes()})
disallowed={'.so','.exe','.kmb','.kmx','.dll','.pyd','.o','.pyc','.npz','.qed','.zipx'}
nested=[]
def inspect(k,v):
    assert not Path(k).is_absolute() and '..' not in Path(k).parts
    assert Path(k).suffix.lower() not in disallowed,k
    assert not v.startswith((b'\x7fELF',b'MZ')),k
    if v.startswith(b'PK\x03\x04'):
        with zipfile.ZipFile(io.BytesIO(v)) as z:
            nested.append(dict(path=k,entries=len(z.namelist()),sha256=hashlib.sha256(v).hexdigest()))
            for n in z.namelist():inspect(n,z.read(n))
for k,v in files.items():inspect(k,v)
path=root/'source.zip'
with zipfile.ZipFile(path,'w') as z:
    for name in sorted(files):
        info=zipfile.ZipInfo(name,(2026,12,25,0,0,0))
        info.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
        z.writestr(info,files[name],compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
audit=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),entries=len(files),nested=nested,
           file_hashes={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
(root/'source-audit.json').write_text(json.dumps(audit,indent=2),newline='\n')
print(audit['sha256'],len(files),nested)
if '--rebuild' in sys.argv:
    tree=root/'repro'
    tree.mkdir()
    with zipfile.ZipFile(path) as z:z.extractall(tree)

