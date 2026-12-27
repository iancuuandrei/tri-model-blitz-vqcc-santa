"""Independently compare ZIP members, ZIP bytes and the external ledger."""
from pathlib import Path
import hashlib,sys,zipfile,json
def digest(b):return hashlib.sha256(b).hexdigest()
def compare(a,b):
    facts={}
    with zipfile.ZipFile(a/'best.zip') as x,zipfile.ZipFile(b/'best.zip') as y:
        assert x.namelist()==y.namelist() and len(x.namelist())==16
        for n in x.namelist():
            assert x.read(n)==y.read(n),n
            facts[n]=digest(x.read(n))
    for n in ['best.zip','loader_costs.json']:
        data=(a/n).read_bytes()
        assert data==(b/n).read_bytes(),n
        facts[n]=digest(data)
    return dict(count=len(facts),identical=True,sha256=facts)
if __name__=="__main__":print(json.dumps(compare(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
