# SPDX-License-Identifier: Apache-2.0
"""Combine the independent NORM timing change and its extended local proof."""
from foldkey import *
import zipfile
def patch(z):
    p=BASE/'astra/follow_norm'
    a=p/'norm9475-source.zip'
    assert sha(a)=='64d51a87571d35b2a841289a4a453fed1f703653b0c37fdfb7b8fd1e1855f579'
    header=b'# Modified for the December 2026 VQCC inverse square root research release.\n'
    items={}
    with zipfile.ZipFile(a) as new,zipfile.ZipFile(BASE/'scratch/release_cube3.zip') as original:
        for f in ('vendor/norm_root.py','branches.py'):
            w=z/f
            assert w.read_bytes()==original.read(f).replace(header,b'')
            q=new.read(f).replace(header,b'')
            w.write_bytes(q)
            items[f]={'digest':sha(w),'original_parent_sha256':digest(original.read(f)),'supplied_sha256':digest(new.read(f))}
    return items
def join(tag='key4',base='key3'):
    z=BASE/'work'/tag
    if not z.exists():z=project(tag,base)
    else:
        assert not (z/'output').exists() and not (BASE/f'receipts/{tag}_basis.json').exists()
        for f in z.rglob('*'):
            if f.is_file():assert sha(f)==sha(BASE/'work'/base/f.relative_to(z))
    k=json.loads((BASE/f'receipts/{base}_basis.json').read_text())
    k['astra_norm']=patch(z)
    write(tag+'_basis',k)
    return z
if __name__=='__main__':join(*sys.argv[1:])
