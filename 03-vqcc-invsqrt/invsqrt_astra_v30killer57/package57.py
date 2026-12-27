# SPDX-License-Identifier: Apache-2.0
"""Curated source distributions for the compact circuit and the two physical alternatives."""
import zipfile,hashlib,sys,json
from pathlib import Path
root=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def listed(folder,names):
    rows=[folder/name for name in names]
    for sub in ('vendor','LICENSES'):
        rows.extend(p for p in (folder/sub).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return sorted(set(rows))
def manifest(files,folder):
    return ''.join(sha(f)+'  '+f.relative_to(folder).as_posix()+'\n' for f in sorted(files))
def write(path,files):
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for key,p in sorted(files.items()):
            assert '..' not in Path(key).parts
            info=zipfile.ZipInfo(key,(2026,12,27,0,0,0))
            info.external_attr=0o100644<<16
            z.writestr(info,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with zipfile.ZipFile(path) as z:assert z.testzip() is None
    print(path.name,len(files),sha(path))
def notice(folder,message):
    p=folder/'NOTICE'
    s=p.read_text(encoding='utf-8')
    if not s.startswith(message):p.write_text(message+'\n\n'+s,encoding='utf-8',newline='\n')
def publish():
    for path in ('src','direct','dd'):
        notice(root/path,{'src':'''Astra 57, compact exponent inverse square root. Apache License 2.0.
Modified from the supplied local Lane 1 compiler, archive SHA-256
b6d6d38f9f3e1dcd5eae07289132eb2a5c48b48bfd05647db40ef48039b15b7f.
This revision changes scale.py, router.py, core.py, vendor/invsqrt_fc_kit.py,
branches.py and the build wrapper and documentation. It implements a deferred
cofactor phase using the k=7 selector of the first barrel boundary. All other
notices below apply to the historical releases described in those notices.''',
        'direct':'''Astra 57, direct four-bit scale experiment. Apache License 2.0.
Modified from the supplied local Lane 1 compiler, archive SHA-256
b6d6d38f9f3e1dcd5eae07289132eb2a5c48b48bfd05647db40ef48039b15b7f.
The direct version removes scale folding, changes the small-input handling,
recycles the high sign across MAIN and uses finite differences with dirty
temporaries. The narrow lift and four-temporary recovery in oneclean.py
adapt the local Council 6 Astra r2_ho and single-clean AND cascade study.
Historical credit follows.''',
        'dd':'''Astra 57, balanced DD6 experiment. Apache License 2.0.
Modified from the local Wave 10 DD compiler, source archive SHA-256
c590a5d5247cdf09c0370dd9a53abd3bf7e1af5e7d8579ff34c430acc663c68f.
Changes include carry-aware signed coefficient packing, deferred scale
cleanup in inverse normalization, and earlier retirement of high digits.
The digit expressions, shear and sparse schedules were adapted from Lane 1,
archive SHA-256 b6d6d38f9f3e1dcd5eae07289132eb2a5c48b48bfd05647db40ef48039b15b7f.
Its prior notices are included next to this NOTICE in NOTICE_LANE.'''}[path])
    (root/'dd'/'NOTICE_LANE').write_bytes((root/'lane'/'NOTICE').read_bytes())
    common='activation affine_erase angles binary bm branches build clifford core domain endpoint formulae front head lanes ledger logic oracle polynomial prefix program proof_rewrites rare router scale shear sparse'.split()
    cr=common+' class_opt exception folded h1 hsearch numeric residue stream verify_logic'.split()
    dd=common+' arithmetic bank guard lift polynomial_dd predict'.split()
    def modules(names):return [s+'.py' for s in names]+['check.sh','LICENSE','NOTICE']
    src=root/'src'
    expected=[src/'output'/s for s in ['invsqrt.kmb','invsqrt.kmx','parent.kmx','stages.json']]
    (src/'expected.sha256').write_text(manifest(expected,src),newline='\n')
    files=listed(src,modules(cr+['audit_cost','edges','rebuild'])+['README.md','expected.sha256'])
    (src/'MANIFEST.sha256').write_text(manifest(files,src),newline='\n')
    files.append(src/'MANIFEST.sha256')
    write(root/'source.zip',{p.relative_to(src).as_posix():p for p in files})
    if '--source-only' in sys.argv:return
    exp=files+listed(root/'direct',modules(cr+['oneclean']))+listed(root/'dd',modules(dd)+['NOTICE_LANE'])
    exp+=[src/n for n in ('workspace_probe.py','coarse.cpp','coarse.py','parity_sweep.py','screen.py','searchfit.py','explore.cpp','screen.cpp')]
    exp.extend(p for p in (root/'research').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    exp+=[root/'EXPERIMENTS.md',root/'verify57.py']
    write(root/'experiments.zip',{p.relative_to(root).as_posix():p for p in exp})
if __name__=='__main__':publish()
