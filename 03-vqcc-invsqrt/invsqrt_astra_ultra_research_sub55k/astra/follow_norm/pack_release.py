"""Deterministic source package. Generator diff is confined to vendor/norm_root.py."""
from env_local import *
from extend_proof import extended
import zipfile
def sha(x):return hashlib.sha256(x).hexdigest()
def archive(out,rows):
    path=HERE/out
    assert path.resolve().is_relative_to(HERE)
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9)as z:
        for name,value in sorted(rows.items()):
            assert not name.lower().endswith(('.kmx','.kmb','.exe','.npz','.pyc'))
            info=zipfile.ZipInfo(name,(2026,12,27,0,0,0))
            info.create_system=3
            info.external_attr=(0o100755 if name.endswith('.sh')else 0o100644)<<16
            z.writestr(info,value,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert all(z.read(k)==v for k,v in rows.items())
    print(path.name,digest(path),len(rows),path.stat().st_size)
def make(src='norm9475'):
    root=(HERE/src).resolve()
    assert root.is_relative_to(HERE)
    parent=HERE/'cube3-clean.zip'
    if not parent.exists():parent=PROJECT/'source.zip'
    assert digest(parent)=='005a29b318bf9780bb79b08c41bb7f31cd36131426a1d26397eaeb2160367658'
    with zipfile.ZipFile(parent)as z:
        rows={k:z.read(k) for k in z.namelist()if not k.endswith('/')}
    original=dict(rows)
    def replace(name,a,b):
        old=rows[name].decode()
        assert old.count(a)==1,(name,a)
        rows[name]=old.replace(a,b).encode()
    rows['vendor/norm_root.py']=(root/'vendor/norm_root.py').read_bytes()
    rows['branches.py']=extended(rows['branches.py'].decode()).encode()
    replace('check.sh','--threads 2','--threads 1')
    replace('check.sh','RAYON_NUM_THREADS=2','RAYON_NUM_THREADS=1')
    rows['NOTICE']=('Inverse square root for VQCC, compressed normalization, December 2026.\n'
        'This revision changes only the NORM generator on top of cube3. The\n'
        'optional branch proof also enumerates controls first measured during a\n'
        'repair. The local verification launcher uses one CPU thread.\n\n').encode()+rows['NOTICE']
    rows['expected.sha256']=''.join(digest(root/k)+'  '+k+'\n' for k in
        ('output/invsqrt.kmb','output/invsqrt.kmx','output/parent.kmx','output/stages.json')).encode()
    replace('README.md','The parent is Astra #69.','The parent is cube3, derived from Astra #69.')
    replace('README.md','539e7e140f8bd7c2068cf8dd491e3c4764e3f143b929460b849fa1bf8c4c6547',digest(root/'output/invsqrt.kmb'))
    replace('README.md','The remaining repair outcomes','The NORM proof separately enumerates all four assignments of its two coupled measurement controls, including the control measured inside the interval. The remaining repair outcomes')
    replace('README.md','## Implementation','''## Normalization

Only the inverse tape in vendor/norm_root.py changes the emitted computation. The forward cost remains 52. The inverse now costs 42.75 expected products. Two independent 17-switch networks use the four scale bits and their three low pair products. A shared parity of switch differences makes the two high records erasable with quadratic signs. The missing third threshold is reconstructed only on outcomes that need it. Its expected cost is 3/4 of a product. The entire computation stays within 36 qubits.

## Other inherited stages''')
    for a,b in [('22,222','22,332'),('1,236','1,237'),('1451.500000','1449.250000'),('60741.771167745','60660.771167745')]:
        replace('README.md',a,b)
    manifest=sorted(k for k in rows if k!='MANIFEST.sha256')
    replace('README.md','Use CPython 3.13 and NumPy 2.5.5.','This revision was rebuilt with CPython 3.13.7 and NumPy 2.4.4.')
    rows['MANIFEST.sha256']=''.join(sha(rows[k])+'  '+k+'\n'for k in manifest).encode()
    diff=sorted(k for k,v in rows.items() if original[k]!=v)
    assert diff==['MANIFEST.sha256','NOTICE','README.md','branches.py','check.sh','expected.sha256','vendor/norm_root.py']
    name='norm9475-source.zip'
    archive(name,rows)
    save('package.json',dict(parent_sha256=digest(parent),archive_sha256=digest(name),
            generator_diff=['vendor/norm_root.py'],all_revised_files=diff,
            artifact_hashes={k:digest(root/k)for k in ('output/invsqrt.kmb','output/invsqrt.kmx','output/parent.kmx','output/stages.json')},
            source_hashes={k:sha(rows[k])for k in diff}))
    if len(sys.argv)>2:
        out=(HERE/sys.argv[2]).resolve()
        assert out.is_relative_to(HERE)and not out.exists()
        with zipfile.ZipFile(name)as z:
            assert all((out/k).resolve().is_relative_to(out)for k in z.namelist())
            z.extractall(out)
if __name__=='__main__':make(sys.argv[1] if len(sys.argv)>1 else 'norm9475')


