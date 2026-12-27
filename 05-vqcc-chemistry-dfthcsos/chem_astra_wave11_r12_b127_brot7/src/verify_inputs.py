# SPDX-License-Identifier: Apache-2.0
"""Pin both data files and the Google source tree without importing any external trainer."""
from pathlib import Path
import os,hashlib,sys,json,subprocess
from importlib.metadata import version
root=Path(os.environ['DFTHCSOS']).resolve().parents[1]
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def audit(out):
    files={}
    for line in Path(__file__).with_name('official.sha256').read_text().splitlines():
        h,f=line.split()
        chk=sha(root/f)
        if chk!=h:raise RuntimeError('Bad SHA-256 for '+f)
        files[f]=chk
    info=dict(files=files,python=sys.version,versions={key:version(key) for key in ['numpy','scipy','torch']},gxx=subprocess.check_output(['g++','--version'],text=True).splitlines()[0])
    Path(out+'.json').write_text(json.dumps(info,indent=2))
    print(out,info,flush=True)
if __name__=='__main__':audit(sys.argv[1])
