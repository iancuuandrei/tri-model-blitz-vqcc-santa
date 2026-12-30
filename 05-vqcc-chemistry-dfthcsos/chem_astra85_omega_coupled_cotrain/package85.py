# SPDX-License-Identifier: Apache-2.0
"""Package the engine and optional native verifier bridge without input data."""
from pathlib import Path
import hashlib, zipfile, json
root=Path(__file__).resolve().parent
engine=['omega_cotrain85.py','omega_perm85.cpp','omega_perm85.dll','build85.py',
        'bank_solver82.py','bank_solver82.cpp','bank_solver82_v2.dll','REPLAY85.md','LICENSE']
bridge=['v7_tools80.py','price_transition.py','chains80.py','trace80.py','partial80.py','frontier.py',
        'fusion80.py','beam.py','leaders.py','gates77.py','cost80.py','common.py','synth.py','hybrid77.dll','planes.dll']
files=[root/s for s in engine+bridge]+list(root.glob('NOTICE*'))+list((root/'notices').glob('*'))
def member(z,filename,content):
    info=zipfile.ZipInfo(filename,date_time=(2026,12,27,0,0,0))
    z.writestr(info,content,compress_type=zipfile.ZIP_DEFLATED)
def main():
    out=root/'omega_cotrain85.zip'
    with zipfile.ZipFile(out,'w') as z:
        pins={}
        for p in sorted({p for p in files if p.is_file()}):
            b=p.read_bytes()
            k=p.relative_to(root).as_posix()
            pins[k]=hashlib.sha256(b).hexdigest()
            member(z,k,b)
        member(z,'MANIFEST.json',json.dumps(pins,indent=2).encode())
        member(z,'results/',b'')
        member(z,'README.txt',b'Omega standalone lock engine and optional #80 verification bridge.\nSee the Trainer integration section of REPLAY85.md. The full experiment\ncommands require the original workspace. Compiler child processes need\nthe official package at its original relative depth. No research data\nor checkpoints are distributed in this archive.\n')
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        for k,d in pins.items():assert hashlib.sha256(z.read(k)).hexdigest()==d
    print(len(pins),out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':main()
