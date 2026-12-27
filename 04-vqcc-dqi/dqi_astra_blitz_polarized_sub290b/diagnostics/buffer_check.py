import kickmix as km
from pathlib import Path
import hashlib, json
from validate import KM,VER,sha
assert Path(km.__file__).resolve()==KM.resolve()
assert sha(VER)=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
assert sha(KM)=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
p=Path('stack/local/first.kmb')
ref=json.loads(Path('receipts/candidate/official-0.json').read_text())
assert sha(p)==ref['circuit_sha256']
c=km.Circuit.from_file(str(p),format='kmb')
print('loaded',flush=True)
d=c.reaction_depth()
assert d==ref['reaction_depth']
print('matched reaction depth',d,flush=True)
