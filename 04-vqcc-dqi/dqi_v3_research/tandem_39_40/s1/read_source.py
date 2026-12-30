# SPDX-License-Identifier: Apache-2.0
"""Read only selected plain-text modules embedded in the pinned source."""
from pathlib import Path
import zipfile, sys, re, hashlib
zf=Path('../../source76/vendor/dqi_source.zip')
assert hashlib.sha256(zf.read_bytes()).hexdigest()=='49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763'
with zipfile.ZipFile(zf) as z:
    for name in z.namelist():
        if name.rsplit('/',1)[-1] in (sys.argv[1].split(',')):
            print(name)
            lines=z.read(name).decode().splitlines()
            for i,l in enumerate(lines):
                if len(sys.argv)==2 and re.match(r'^def ',l):
                    print(i+1,l)
                elif len(sys.argv)>2 and any(int(u)<=i+1<=int(v) for u,v in [s.split('-') for s in sys.argv[2:]]):
                    print(i+1,l)
