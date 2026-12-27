# SPDX-License-Identifier: Apache-2.0
"""Check the frozen inputs before each analysis, without building any circuit."""
from pathlib import Path
import zipfile,hashlib,json,sys
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'dqi_astra_wave11_q889_sub303b'
def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def prep():
    entries={}
    for name in ('source.zip','evidence.zip','RESULTS.md','dqi.kmb'):
        entries[name]=digest(BASE/name)
    assert entries['source.zip']=='7ff5af6fe753b63a8f8d2bf8ace4601648c5c0135c677452fd42eb9558dc365a'
    assert entries['dqi.kmb']=='ef75dc95193125531596829b2e00df9c88e15cbb9f5a9893f66cdd88aa60c501'
    for z in ('source','evidence'):
        with zipfile.ZipFile(BASE/(z+'.zip')) as f:
            for n in f.namelist():
                assert (ROOT/z/n).resolve().is_relative_to(ROOT/z)
                if n.endswith('/'):continue
                if not (ROOT/z/n).exists():f.extract(n,ROOT/z)
                assert f.read(n)==(ROOT/z/n).read_bytes()
    info=json.loads(Path('evidence/release/stack/local/cached.resources.json').read_text())
    assert info['sha256']==entries['dqi.kmb']
    with open('stages.txt','w') as f:
        for s in info['stages']:print(s['stage'],s['start'],s['stop'],s['static_T'],file=f)
    Path('inputs.json').write_text(json.dumps(entries,indent=2))
    print(entries)
if __name__=='__main__': prep()
