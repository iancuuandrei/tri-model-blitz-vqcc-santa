# SPDX-License-Identifier: Apache-2.0
"""One-time import from the pinned source trees. Never read an upstream circuit."""
from pathlib import Path
import hashlib, json, zipfile
base=Path(__file__).resolve().parent
repo=base.parents[2]/'00-alphaevolve-arena/research/sota_repos'
out=base/'vendor'
manifest=json.loads((base/'source_manifest.json').read_text())
hashes={}
def add(dest,b):
    b.decode('utf-8')
    assert b'\0' not in b and '..' not in dest.parts and dest.is_relative_to(out)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(b)
    hashes[dest.relative_to(base).as_posix()]=hashlib.sha256(b).hexdigest()
for rel,expected in manifest.items():
    if '/sota_repos/' not in rel:continue
    short=rel.split('/sota_repos/')[1]
    src=repo/short
    if src.name in ('dqi_source.zip','source_zip'):continue
    if short.startswith('manwithacat-tools/') and not (src.name.startswith('qhdl_') or src.name in ('LICENSE','NOTICE','c20_and_merge_scan.py')):continue
    if not short.startswith(('manwithacat-tools/','google-vqcc-compilers/','acceleratorer-vqcc/')):continue
    b=src.read_bytes()
    assert hashlib.sha256(b).hexdigest()==expected,src
    add(out/short,b)
for name,src,digest in [
    ('syed',repo/'manwithacat-voodoo/vendor/syed-asad-ali-v12/dqi_source.zip','49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763'),
    ('jet',repo/'acceleratorer-vqcc/src/dqi/qv2_m4/kit/repo/runs/20261119T035200Z-dqi-split-finish/jet_terminal17_kit/source_zip','5aa1727788f0d7911bc1b7ff73095d009b11bd6381aa719bcfc73a87e13dfbc5')]:
    with src.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest
    with zipfile.ZipFile(src) as z:
        for path in z.namelist():
            if not path.endswith('/'):add(out/name/path,z.read(path))
(base/'vendor_hashes.json').write_text(json.dumps(hashes,sort_keys=True,indent=2))
print('Checked and imported',len(hashes),'text files')
