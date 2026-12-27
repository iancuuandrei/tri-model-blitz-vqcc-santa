# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from evidence import evidence,sha,R
from method11 import write
from check_release import audit
import zipfile
if __name__=='__main__':
    evidence()
    write()
    names=['best.zip','full32.zip','source.zip','evidence.zip','METHOD.md']
    (R/'SHA256SUMS.txt').write_text(''.join(f'{sha(R/n)}  {n}\n'for n in names),encoding='ascii',newline='\n')
    audit(R)
    for n in names:print(sha(R/n),n,(R/n).stat().st_size,flush=True)
    with zipfile.ZipFile(R/'evidence.zip')as f:
        assert f.read('check_release.py')==Path('check_release.py').read_bytes()
        for key in ['best','full32']:
            proof=R/(key+'.packets.json')
            assert f.read('packets/'+proof.name)==proof.read_bytes()
