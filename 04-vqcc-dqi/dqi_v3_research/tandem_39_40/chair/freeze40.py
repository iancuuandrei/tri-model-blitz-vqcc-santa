# SPDX-License-Identifier: Apache-2.0
"""Freeze the audited variant in a deterministic, source-only archive."""
from pathlib import Path
import zipfile,io,json,hashlib,sys
root=Path(__file__).resolve().parents[1]
src=root/'candidate'
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def valid(k,v):
    assert not Path(k).is_absolute() and '..' not in Path(k).parts and ':' not in k
    assert Path(k).suffix.lower() not in {'.kmb','.kmx','.dll','.pyd','.exe','.pyc','.so','.obj','.a','.lib','.npz','.qed'}
    if v.startswith(b'PK\x03\x04'):
        with zipfile.ZipFile(io.BytesIO(v)) as z:
            for n in z.namelist():valid(n,z.read(n))
def archive():
    obj=read(src/'receipts/resources55.json')
    assert obj['raw_T']==325136 and obj['Q']==889 and obj['Z_POW']==0 and obj['num_bits']<699050
    assert obj['static_T']==325796-977 and obj['sha256']==sha(src/'dqi.kmb')
    assert read(src/'stack/summary40.json')==read(root/'tmp/check02/stack/summary40.json')
    original=src/'SOURCES.sha256'
    data={}
    for line in original.read_text().splitlines():
        h,k=line.split('  ',1)
        assert k not in data and (src/k).resolve().is_relative_to(src)
        v=(src/k).read_bytes()
        assert digest(v)==h,k
        valid(k,v)
        data[k]=v
    assert len(data)==561
    data['expected.json']=(json.dumps(dict(selected="Full",variants=dict(Full=obj)),indent=2)+'\n').encode()
    note='''# DQI R40, 30 December 2026

Changes to #76 under Apache-2.0. Preserve LICENSE, NOTICE and the upstream
attributions. The frozen target in expected.json records a resource
measurement only. It is not a statement of zero errors or certification.

The converter reuses the known evaluation rows of a polynomial product,
augments them with two missing rows, and maps the combined evaluations back
to its quadratic remainder. A pair of linear changes cancels the unknown
initial tail. The three return heads use a common source correction after
the previous heads have been measured. There are 15 forward and 21 reverse
groups with 225 and 752 fewer nonlinear gates respectively. The number of
measurement bits, width and locations of exceptional inversions are checked
separately. No search over verification salts is part of the build.

sweep76.py and joint76.py install the arithmetic in polarized_gf16_kernels.py.
stack/code/component.py checks the group counts and width before serialization.
resources55.py checks the new stage totals. run76.sh, arena76.cpp,
paged_new.cpp and validate.py adapt only memory limits and temporary-file
placement. No official code is patched. README.md, NOTICE, expected.json
and SOURCES.sha256 identify this variant. Earlier change notes refer to
their respective historical versions.
'''
    data['CHANGES40.md']=note.encode()
    data['NOTICE']+=b'R40 distribution also updates README.md, expected.json, SOURCES.sha256 and adds CHANGES40.md.\n'
    s=data['README.md'].decode().replace('# DQI 76 for 889 qubits','# DQI R40 for 889 qubits\n\nModified 2026-12-30. See CHANGES40.md and NOTICE.')
    a=s.index('The Linux scopes');b=s.index('The algorithm has exceptional',a)
    s=s[:a]+'''The Linux scopes disable CUDA and swap. Build, lowering, native and official limits are 364, 352, 1024 and 3072 MiB respectively. Large arrays may use temporary files under the working directory. Use an isolated extraction and empty tmp directory. The Google CLI runs with two workers. Allow enough time for DrvFS mappings. Additional upstream tests are separate from the build. No certification is implied by these instructions.

'''+s[b:]
    data['README.md']=s.encode()
    data['SOURCES.sha256']=''.join(f'{digest(data[k])}  {k}\n' for k in sorted(data)).encode()
    dest=root/'source40.zip';dst=root/'repro'
    assert not dest.exists() and not dst.exists()
    with zipfile.ZipFile(dest,'x') as out:
        for k in sorted(data):
            z=zipfile.ZipInfo(k,(2026,12,30,0,0,0))
            z.create_system=3;z.external_attr=(0o100755 if k.endswith('.sh')else 0o100644)<<16
            out.writestr(z,data[k],compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    with zipfile.ZipFile(dest)as z:
        assert sorted(data)==z.namelist()
        for k,v in data.items():assert z.read(k)==v,k
        dst.mkdir()
        z.extractall(dst)
    print('frozen',len(data),sha(dest),obj,flush=True)
if __name__=='__main__':archive()
