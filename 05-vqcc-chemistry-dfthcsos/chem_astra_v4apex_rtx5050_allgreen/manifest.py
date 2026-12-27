# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import hashlib,sys
root=Path(__file__).resolve().parent
def entries():
    items=[]
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name!="SHA256SUMS.txt" and "__pycache__" not in p.parts:
            with p.open('rb') as f: val=hashlib.file_digest(f,"sha256").hexdigest()
            items.append(f"{val}  {p.relative_to(root).as_posix()}")
    return items
def verify_protected():
    for item in (root/"protected_B28.sha256").read_text().splitlines():
        h,f=item.split('  ',1)
        with (root/f).open('rb') as file:
            assert hashlib.file_digest(file,"sha256").hexdigest()==h,f
    print("All four protected B28 archives match")
if __name__=="__main__":
    verify_protected()
    p=root/"SHA256SUMS.txt"
    if sys.argv[1:]==["write"]:
        p.write_text("\n".join(entries())+"\n",encoding="utf-8")
    elif sys.argv[1:]!=["check"]:
        raise ValueError("use check or write")
    a,b=p.read_text(encoding="utf-8").splitlines(),entries()
    assert a==b,sorted(set(a)^set(b))[:12]
    print("Verified",len(b),"file digests")
    print("SHA256SUMS.txt",hashlib.sha256(p.read_bytes()).hexdigest())
