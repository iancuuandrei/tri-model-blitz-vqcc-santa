from pathlib import Path
import zipfile,hashlib
files='NOTICE LICENSE README.md kernel.cpp tables.py synth.py packet.py build.py b63.py audit.py exact.py validate.py partition.py bench.py search.py explore.py diagnose.py recipe.json certify.sh run_cpu.ps1 package.py compare.py'.split()
files.extend(str(p.as_posix()) for folder in ('notices','inputs') for p in Path(folder).glob('*') if p.is_file())
Path('release').mkdir(exist_ok=True)
with zipfile.ZipFile("release/source.zip","w") as z:
    for name in sorted(files):
        b=Path(name).read_bytes()
        zi=zipfile.ZipInfo(name,(2026,1,1,0,0,0));zi.create_system=3;zi.external_attr=0o100644<<16
        z.writestr(zi,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
print(hashlib.sha256(Path('release/source.zip').read_bytes()).hexdigest())
