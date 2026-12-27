# SPDX-License-Identifier: Apache-2.0
"""Regenerate the source distribution using an allowlist, without circuit inputs."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import hashlib,json,sys
root=Path(__file__).resolve().parent
def sha(data):return hashlib.sha256(data).hexdigest()
def pack(dest):
    banned={'.kmb','.kmx','.dll','.pyd','.so','.exe','.pyc','.bin','.npz','.obj','.pdb','.o','.log'}
    paths=set()
    for p in root.iterdir():
        if p.is_file() and (p.suffix in ('.py','.cpp','.hpp','.ps1','.md','.sh','.rs') or p.name in ('NOTICE','LICENSE','expected.json','tower_terms.json','gf64_layout.json')):
            if p.name not in ('build_native.ps1','rebuild.ps1','fixed_scan.py','weight_smoke.py','REBUILD.md'):paths.add(p)
    for d in ('stack/code','stack/fixed_input','vendor/scripts','notices','vendor/native/src','search'):
        for p in (root/d).rglob('*'):
            if p.is_file() and p.suffix not in banned and '__pycache__' not in p.parts:
                if d=='stack/code' and p.name in ('sandbox.py','build_np.py','tagbuild.py'):continue
                if d=='search' and ('results' in p.parts or p.suffix not in ('.cpp','.py','.jsonl','.h')):continue
                paths.add(p)
    for name in ('vendor/dqi_source.zip','vendor/rng.rs','vendor/native/LICENSE','vendor/native/setup.py'):
        paths.add(root/name)
    items={p.relative_to(root).as_posix():p.read_bytes() for p in sorted(paths)}
    for k,data in items.items():
        assert not k.startswith('/') and '..' not in Path(k).parts
        assert Path(k).suffix not in banned,k
        import re
        assert not re.search(rb'(?:[A-Za-z]:[\\/]|/mnt/\w/)(?:tri-model-blitz|Codex)[\\/]|sota_strike[\\/]dqi_', data), k
    with ZipFile(root/'vendor/dqi_source.zip') as f:
        assert all(Path(key).suffix.lower() not in banned for key in f.namelist())
    items['SOURCES.sha256']=''.join(f'{sha(data)}  {k}\n' for k,data in sorted(items.items())).encode('utf-8')
    with ZipFile(dest,'x',compression=ZIP_DEFLATED,compresslevel=7) as z:
        for k,data in sorted(items.items()):
            info=ZipInfo(k,(2026,12,26,0,0,0))
            info.create_system=3
            info.external_attr=(0o100755 if k.endswith('.sh') else 0o100644)<<16
            z.writestr(info,data,compress_type=ZIP_DEFLATED,compresslevel=7)
    with ZipFile(dest) as z:
        assert len(z.namelist())==len(items)
        assert all(z.read(k)==v for k,v in items.items())
    print(json.dumps(dict(files=len(items),bytes=dest.stat().st_size,sha256=sha(dest.read_bytes()))))
if __name__=='__main__':pack(Path(sys.argv[1]))
