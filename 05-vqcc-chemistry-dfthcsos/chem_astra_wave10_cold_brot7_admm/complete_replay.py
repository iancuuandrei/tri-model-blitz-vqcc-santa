# SPDX-License-Identifier: Apache-2.0
"""Check all original modules before staging the final diagnostics and expanded digest list."""
from pathlib import Path
import hashlib,json,zipfile,sys
def sha(data):return hashlib.sha256(data).hexdigest()
dest=Path("replay")
s=dest/'src'
meta=dict(unchanged=[],extensions=[],sources={},source_zip=sha(Path('release/source.zip').read_bytes()))
rebuild=dest/'work/rebuild.json'
check=json.loads(rebuild.read_text())
assert not check['mismatches']
with zipfile.ZipFile('release/source.zip') as archive:
    for name in archive.namelist():
        assert name.startswith('src/') and '..' not in name
        payload=archive.read(name)
        p=dest/name
        meta['sources'][name]=sha(payload)
        if p.is_file():
            if name=='src/expected.json':
                old=json.loads(p.read_bytes())
                new=json.loads(payload)
                assert all(new[k]==v for k,v in old.items())
                meta['previous_manifest_size']=len(old)
            else:
                assert payload==p.read_bytes(),name
                meta['unchanged'].append(name)
                continue
        meta['extensions'].append(name)
        p.write_bytes(payload)
assert set(meta['sources'])=={p.relative_to(dest).as_posix() for p in s.iterdir() if p.is_file()}
(dest/'work/replay-stage1.json').write_text(json.dumps(check,indent=2))
(dest/'work/source-comparison.json').write_text(json.dumps(meta,indent=2))
print('Checked',len(meta['unchanged']),'previously staged files. Added',meta['extensions'])
