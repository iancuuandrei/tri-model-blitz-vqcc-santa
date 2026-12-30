"""Run with the original Kickmix Python module installed."""
import hashlib,io,json
from pathlib import Path
import kickmix
root=Path(__file__).resolve().parent
result={}
for key in ('q36','q43','seven43','wide'):
    p=root/key
    text=kickmix.Circuit.from_file(p/'invsqrt.kmx')
    binary=kickmix.Circuit.from_file(p/'invsqrt.kmb')
    assert text==binary
    out=io.BytesIO()
    text.to_file(out,format='kmb')
    raw=out.getvalue()
    assert raw==(p/'invsqrt.kmb').read_bytes()
    result[key]=dict(ops=len(text),sha256=hashlib.sha256(raw).hexdigest())
print(result)
(root/'roundtrip.json').write_text(json.dumps(result,indent=2)+'\n')

