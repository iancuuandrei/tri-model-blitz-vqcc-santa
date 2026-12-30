# SPDX-License-Identifier: Apache-2.0
"""Pin all artifacts and the allowed read-only source tree. No wildcard sibling reads."""
from pathlib import Path
import hashlib,sys,json
from working_set import limit_rss
limit_rss(1040)
D=Path(__file__).parent.resolve()
S=D.parent
OLD=S/'chem_astra_gpu94_shl320_plsb_planted_sub243m'
NEON=S/'chem_v4_council/council_02/c2_splitL_plsb_neon/v8_plsb_splitL_patch.py'
SRC=S/'chem_astra_v7apex_rtx5050_allgreen/runs/D/probe/refined'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pins():
    assert sha(SRC/'state.json')=='9ca77d979d41050450ddfac165c171f584a37fb060d24f16ae5afcc7e5dc9ad4'
    files=[SRC/'state.json']
    for k,h in json.loads((SRC/'state.json').read_text()).items():
        f=SRC/(k+'.npy');assert sha(f)==h
        files.append(f)
    files+= [NEON,S/'chem_v4_council/DISCOVERY_ARCHIVE/SCHEMA.json']
    for p in sorted(D.iterdir()):
        if p.is_file() and p.suffix in ('.py','.cpp','.ps1') and p.name!='v8_plsb_splitL_patch.py' and (OLD/p.name).is_file():
            files.append(OLD/p.name)
    files+= [OLD/k for k in ('zero94.py','compile94.py','proof94.py','leader94.py','train94.py','scale94.py','anchors94.py','late94.py')]
    from readback import PINS,ref,dm
    from costs90 import cp
    files+=[Path(dm.__file__),Path(cp.__file__),Path(ref.__file__),Path(ref.PACKAGED_FCIDUMP),Path(ref.PACKAGED_FIXED_SHIFTS)]
    out={str(p):sha(p) for p in files}
    assert [out[str(x)] for x in (ref.PACKAGED_FCIDUMP,ref.PACKAGED_FIXED_SHIFTS,dm.__file__,ref.__file__)]==list(PINS.values())
    (D/'inputs95.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
def inventory():
    return [p for p in sorted(D.rglob('*')) if p.is_file() and p.name!='SHA256SUMS.txt' and '__pycache__' not in p.parts]
def build():
    pins()
    data=[sha(p)+'  '+p.relative_to(D).as_posix() for p in inventory()]
    (D/'SHA256SUMS.txt').write_text('\n'.join(data)+'\n',encoding='utf-8')
    print(len(data),'files')
def verify():
    hashes=(D/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
    for line in hashes:
        value,rel=line.split('  ',1);p=(D/rel).resolve()
        assert p.is_relative_to(D) and sha(p)==value,rel
    for p,value in json.loads((D/'inputs95.json').read_text()).items():
        assert sha(p)==value,p
    print(len(hashes),'local SHA-256 values and all external input pins matched')
if __name__=='__main__':verify() if '--verify' in sys.argv else build()
