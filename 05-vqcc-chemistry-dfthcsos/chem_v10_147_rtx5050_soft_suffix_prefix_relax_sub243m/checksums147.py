# SPDX-License-Identifier: Apache-2.0
"""Make and verify a local manifest. All paths are relative to the run folder."""
import ctypes as ct
from pathlib import Path
import hashlib,sys
k=ct.WinDLL("kernel32",use_last_error=True)
assert k.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2<<20),ct.c_size_t(130000000),4)
root=Path(__file__).resolve().parent
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
dest=root/'SHA256SUMS.txt'
def check():
    entries={}
    for line in dest.read_text(encoding='utf-8').splitlines():
        sha,name=line.split('  ',1)
        p=(root/name).resolve(strict=True)
        assert p.is_relative_to(root) and name not in entries
        assert digest(p)==sha,name
        entries[name]=sha
    assert all(x in entries for x in ('best.zip','RESULTS.md','results.json','trials.csv','official.json','receipts/final_nvidia_smi.txt'))
    print('PASS',len(entries),'files',entries['best.zip'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='make':
        files=[p for p in root.rglob('*') if p.is_file() and p!=dest and not any(part in ('__pycache__','_tmp') for part in p.parts)]
        lines=[digest(p)+'  '+p.relative_to(root).as_posix() for p in sorted(files)]
        dest.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    else:assert sys.argv[1]=='check'
    check()
