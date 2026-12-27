# SPDX-License-Identifier: Apache-2.0
"""Package the wave 10 controller using its original member allowlist."""
import sys,hashlib
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
root=Path(__file__).resolve().parents[1]
src=root/sys.argv[1]
dest=root/sys.argv[2]
assert src.resolve().is_relative_to(root) and dest.resolve().is_relative_to(root)
def sha(x):return hashlib.sha256(x).hexdigest()
labels={n.split('  ',1)[1] for n in (src/'SOURCES.sha256').read_text().splitlines()}
labels.update('inverse20.py compact19.py lift64.py retire_child.py test_inverse20.py test_retire.py test_fused.py test_lift64.py test_phase77.py emit.sh'.split())
for extra in ['reduced17.py','test_reduced17.py','KERNELS.md','verify_release.ps1']:
    if (src/extra).exists():labels.add(extra)
items={name:(src/name).read_bytes() for name in sorted(labels)}
assert all(not Path(n).is_absolute() and '..' not in Path(n).parts and Path(n).suffix.lower() not in {'.kmb','.pyd','.so','.exe','.kmx','.npz','.qed','.pyc'} for n in items)
items['SOURCES.sha256']=''.join(f'{sha(v)}  {n}\n' for n,v in sorted(items.items())).encode()
with ZipFile(dest,'x',compression=ZIP_DEFLATED,compresslevel=7) as f:
    for name,val in sorted(items.items()):
        member=ZipInfo(name,(2026,12,26,0,0,0))
        member.create_system=3
        member.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
        f.writestr(member,val,compress_type=ZIP_DEFLATED,compresslevel=7)
with ZipFile(dest) as f:
    assert not f.testzip() and all(f.read(n)==v for n,v in items.items())
print('files',len(items),'bytes',dest.stat().st_size,'sha256',sha(dest.read_bytes()))