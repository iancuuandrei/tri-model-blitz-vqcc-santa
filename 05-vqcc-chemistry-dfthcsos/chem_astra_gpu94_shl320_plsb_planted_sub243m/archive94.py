# SPDX-License-Identifier: Apache-2.0
"""Compact numerical archive with the reachable-state witnesses. No binary circuits."""
from pathlib import Path
import zipfile,json,os,hashlib
D=Path(__file__).parent.resolve()
def write(name,items):
    files=sorted(set(items))
    with zipfile.ZipFile(D/name,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for path in files:
            p=(D/path).resolve()
            assert p.is_relative_to(D) and p.is_file()
            i=zipfile.ZipInfo(path,(2026,12,28,0,0,0));i.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(i,p.read_bytes())
    with zipfile.ZipFile(D/name) as z:
        assert z.namelist()==files and z.testzip() is None
        for path in files:assert z.read(path)==(D/path).read_bytes()
    print(name,len(files),hashlib.sha256((D/name).read_bytes()).hexdigest())
def main():
    common=['LICENSE','NOTICE','NOTICE89']+[p.name for p in D.glob('source85_NOTICE*')]+[p.relative_to(D).as_posix() for p in (D/'notices').rglob('*') if p.is_file()]
    src=[p.name for p in D.iterdir() if p.suffix in ('.py','.cpp','.ps1') and p.is_file()]
    write('source94.zip',common+src+['schedules.json','REPRODUCE.md','env_notes94.md'])
    proof=json.loads((D/'proof_best.json').read_text())
    write('verified94.zip',common+['best_submission.npz','independent_best.json','best_submission.cpu.json','proof_best.json','read_archive94.py','sym87.py','working_set.py','inputs94.json','EVIDENCE.md']+[r['trace'] for r in proof['rows']])
if __name__=='__main__':main()

