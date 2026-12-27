# SPDX-License-Identifier: Apache-2.0
"""Independent source extraction, compare exact KMX digest, round-trip via Kickmix."""
import guard
import sys,os,zipfile,hashlib,json
from pathlib import Path
base=Path(__file__).resolve().parents[1]
src=base/'astra/source.zip'; out=base/'work/direct35'
out.mkdir(exist_ok=True)
with zipfile.ZipFile(src) as z:
    for m in ['common.py','digits.py','bound.py','gates.py']:
        assert m in z.namelist()
        z.extract(m,out)
sys.path.insert(0,str(out))
from gates import kmx
import kickmix as km
from common import peak
target=out/'output';target.mkdir(exist_ok=True)
f=target/'invsqrt.kmx'
k=target/'invsqrt.kmb'
def sha(p):
    with p.open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
with f.open('wb') as stream:
    for part in kmx():stream.write(part.encode('ascii'))
assert sha(f)==json.loads((base/'astra/replay.json').read_text())['kmx_sha256']
c=km.Circuit.from_file(str(f),format='kmx')
c.to_file(str(k),format='kmb')
op=c.operation_statistics()
d=dict(kmx_sha256=sha(f),circuit_sha256=sha(k),Q=c.num_qubits,num_ops=len(c),products=op.num_toffoli_like,R=op.num_z_pow(min_clifford_hierarchy_level=4),bytes=k.stat().st_size)
assert d['products']==1605434 and d['R']==45 and d['Q']==35
del c
c=km.Circuit.from_file(str(k),format='kmb')
assert c.num_qubits==d['Q'] and len(c)==d['num_ops']
d.update(peak=peak(),archive=sha(src))
assert d['peak']<500000000
print(d,flush=True)
(base/'receipts/direct35_rebuild.json').write_text(json.dumps(d,indent=2)+'\n')
