# SPDX-License-Identifier: Apache-2.0
"""Package a deterministic source archive without circuits or generated optimizer state."""
import sys,json,hashlib,zipfile,io
from pathlib import Path
base=Path(__file__).resolve().parents[1]
src=base/'src'
roots="""apply_jet.py build_native.py build_heap.ps1 checkpoint.py charge_trace.py charts.py mode_scan.py converter.py coupled.py
extract_factor_order.py gap_kernels.py gf64_layout.json instrumentation.py inverse19.py jet_macros.py LICENSE
local_lower.py native_paths.py neon_kernels.py NOTICE phase_lift.py phase6.py polarized_gf16_kernels.py post.py
provision.py return_pass.py sat_prove_polarized_gf16_r5.py scalar_events.py seams.py source_cache.py
specialize.py stack_core.py symmetry.py test_arithmetic.py THEOREM_POLARIZED_GF16_R5.md tower_terms.json
verify_checkpoint.py verify_reciprocals.py witness.json native_hashes.json verify_hold.py bridges.py widths.py
workspace_heap.cc build.ps1 REBUILD.md""".split()
def add(z,n,v):
    info=zipfile.ZipInfo(n,(2026,12,26,0,0,0))
    info.external_attr=(0o100755 if n.endswith('.sh') else 0o100644)<<16
    z.writestr(info,v,compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
def check(z):
    count=0
    assert len(set(z.namelist()))==len(z.namelist())
    for name in z.namelist():
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
        assert Path(name).suffix.lower() not in {'.kmb','.kmx','.dll','.pyd','.exe','.npz','.so','.pyc','.qed','.view'}
        if name.endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(z.read(name))) as sub:count+=check(sub)
        count+=int(not name.endswith('/'))
    return count
def sha(x):return hashlib.sha256(x).hexdigest()
def main():
    files=[src/item for item in roots]
    for folder in ('notices','vendor','stack/code','stack/fixed_input','native_sources'):
        files+=sorted(p for p in (src/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    archive=base/'source.zip'
    manifest={}
    with zipfile.ZipFile(archive,'w') as z:
        for p in sorted(files):
            name=p.relative_to(src).as_posix()
            raw=p.read_bytes()
            if p.suffix=='.py' and p.parent==src:compile(raw,name,'exec')
            manifest[name]=sha(raw)
            add(z,name,raw)
        add(z,'SHA256SUMS',(''.join(f'{v}  {n}\n' for n,v in manifest.items())).encode())
    with zipfile.ZipFile(archive) as z:
        count=check(z)
        assert not z.testzip()
        for name,expected in manifest.items():assert sha(z.read(name))==expected
        for name,expected in json.loads(z.read('native_hashes.json')).items():assert manifest['native_sources/'+name]==expected
        assert 'NOTICE' in manifest and 'LICENSE' in manifest
        result=dict(sha256=sha(archive.read_bytes()),members=len(z.namelist()),files_including_nested=count,
                    bytes=archive.stat().st_size)
        print(result,flush=True)
        (base/'evidence/archive.json').write_text(json.dumps(result,indent=2)+'\n')
        if len(sys.argv)>1:
            clean=(base/sys.argv[1]).resolve();assert clean.parent==base
            clean.mkdir(exist_ok=False);z.extractall(clean)
if __name__=='__main__':main()
