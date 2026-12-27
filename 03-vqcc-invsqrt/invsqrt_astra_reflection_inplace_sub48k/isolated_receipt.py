# SPDX-License-Identifier: Apache-2.0
"""Compare the main extracted-source rebuild with the measurements on the frozen files."""
from pathlib import Path
import hashlib,json,sys
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def compare(folder):
    root=Path(folder)
    manifest=root/'SHA256SUMS'
    inputs={}
    for line in manifest.read_text().splitlines():
        h,f=line.split('  ')
        assert not f.endswith(('.kmb','.kmx','.raw','.npz','.exe'))
        assert sha(root/f)==h
        inputs[f]=h
    items={}
    for stem in ('invsqrt','q36','q35','front46','front48'):
        for ext in ('.kmx','.kmb'):
            f=stem+ext
            assert sha(root/f)==sha(f)
            items[f]=sha(f)
    words={}
    for f in ('selected.raw','map36.raw','narrow.raw','narrow35.raw'):
        assert sha(root/f)==sha(f)==sha('selected.raw')
        words[f]=sha(f)
    proofs={}
    for f in ('proof.json','q36_proof.json','q35_proof.json'):
        d=json.loads((root/f).read_bytes())
        assert d==json.loads(Path(f).read_bytes())
        proofs[f]=d
    data=dict(input_manifest_sha256=sha(manifest),inputs=len(inputs),gatesets=items,words=words,proofs=proofs,
        pipeline='Source-only native rebuild before adding the separate low-Toffoli variant.',
        latest_source_changes=[f for f,h in inputs.items() if not Path(f).is_file() or sha(f)!=h])
    Path('isolated-build.json').write_text(json.dumps(data,indent=2))
    print(len(inputs),len(items),len(proofs),data['latest_source_changes'])
if __name__=='__main__':compare(sys.argv[1])
