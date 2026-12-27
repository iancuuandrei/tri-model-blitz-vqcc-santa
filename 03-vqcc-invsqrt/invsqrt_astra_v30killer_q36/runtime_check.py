# SPDX-License-Identifier: Apache-2.0
"""External cross-check with the installed unmodified Kickmix library, no shots."""
from pathlib import Path
import kickmix,hashlib,json
p=Path(__file__).resolve().parent/'output'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
so=Path(kickmix.__file__)
assert digest(so)=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
v=so.parent.parent/'verifiers/invsqrt/verify_submission_invsqrt.py'
assert digest(v)=='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a'
a=kickmix.Circuit.from_file(str(p/'invsqrt.kmx'),format='kmx')
b=kickmix.Circuit.from_file(str(p/'invsqrt.kmb'),format='kmb')
assert a==b and a.num_qubits==36
path=p/'kickmix_roundtrip.kmb'
a.to_file(str(path),format='kmb')
assert digest(path)==digest(p/'invsqrt.kmb')
r=dict(kickmix_sha256=digest(so),official_script_sha256=digest(v),kmx_sha256=digest(p/'invsqrt.kmx'),kmb_sha256=digest(path),
       same_circuit=True,byte_identical=True,qubits=a.num_qubits,operations=len(a),official_verifier_run=False)
print(r)
(p/'roundtrip.json').write_text(json.dumps(r,indent=2))

