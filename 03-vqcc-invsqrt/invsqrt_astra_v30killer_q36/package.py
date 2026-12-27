# SPDX-License-Identifier: Apache-2.0
"""Assemble an allowlisted source-only release with no caches, solutions or generated files."""
from pathlib import Path
import ast,zipfile,hashlib,sys,json
root=Path(__file__).resolve().parent
out=root/'source.zip'
files='''generate.py derive.py decisions.py digit_search.py prefix.py core.py schedule.py
synthesis.py quot.py cofactor.py carry_search.py hsearch.py logic.py
emit.py compose.py sharpen.py nested.py front.py h1.py folded.py stream.py residue.py
bm.py scale.py class_opt.py rankfit.py rare.py lanes.py router.py endpoint.py
numeric.py oracle.py calibrate.py searchfit.py screen.py screen.cpp
build.py binary.py affine_erase.py polish.py proof.py
LICENSE NOTICE README.txt requirements.txt'''.split()
files += ['vendor/'+s for s in ('imodel.py','invsqrt_fc_arith.py','invsqrt_fc_kit.py','invsqrt_fc_narrow.py','invsqrt_fk_minand_sb.py','norm_root.py','root.py','scheduler.py','__init__.py')]
files += [p.relative_to(root).as_posix() for p in (root/'LICENSES').rglob('*') if p.is_file()]
def prepare(f):
    b=(root/f).read_bytes()
    if not f.endswith('.py'):return b
    t=b.decode('utf-8-sig').replace('\r\n','\n')
    assert 'SPDX-License-Identifier: Apache-2.0' in t,f
    cuts={'digit_search.py':'def generate','quot.py':'def quad','carry_search.py':'def carry_rows',
          'synthesis.py':'def run','hsearch.py':'def carrytest','class_opt.py':'def run','rankfit.py':'def run','screen.py':'def run',
          'vendor/invsqrt_fk_minand_sb.py':'def solve_cegar','core.py':'def test','affine_erase.py':'def certify',
          'numeric.py':None,'decisions.py':'def build'}
    if cuts.get(f):t=t[:t.index(cuts[f])]
    if f in ['cofactor.py','prefix.py','front.py','folded.py','bm.py','scale.py','rare.py','router.py','binary.py']:
        t=t.split('\nif __name__')[0]
    if f=='rare.py':t=t[:t.index('def vars_for')]+t[t.index('def cheby'):]
    if f=='rankfit.py':t=t.replace('from rare import synth,cols','from rare import cols')
    if f=='bm.py':t=t[:t.index('def dirty')]+t[t.index('def mainstage'):]
    if f=='numeric.py':t=t[:t.index('def load')]+t[t.index('def main'):]
    if f=='front.py':t=t[:t.index('        if __name__')]+t[t.index('    sig[18]'):]
    if f=='lanes.py':t=t[:t.index('def stage1')]+t[t.index('@contextmanager'):t.index('def xor_set')]
    if f=='searchfit.py':
        t=t[:t.index('def words')]+t[t.index('def charge'):t.index('def eval_bits')]
        t=t.replace("            else: a,b,_,c=model(x,int(tag[0]),int(tag[1]),int(tag[2]))","            else: raise ValueError(tag)")
    if f=='decisions.py':t=t[:t.index('def samples')]+t[t.index('def synth'):]
    if f=='derive.py':
        t=t.replace('def derive(dev=False):','def derive():')
        t=t[:t.index('    if dev:')]+t[t.index('    for name,ns,target'):]
        t=t.split('\nif __name__')[0]
    if f=='vendor/invsqrt_fk_minand_sb.py':t=t[:t.index('def load')]+t[t.index('def encode'):]
    if f=='scale.py':
        a=t.index('    if not file.exists():')
        t=t[:a]+'''    a=compute_orders(pre,post,U,V,k)
    file.write_text(json.dumps(a))
    return a
'''+t[t.index('@lru_cache',a):]
    if f=='sharpen.py':pass
    ast.parse(t,filename=f)
    return (t.rstrip()+'\n').encode()
def digest(b):return hashlib.sha256(b).hexdigest()
def make():
    records={f:prepare(f) for f in sorted(files)}
    assert not any(f.lower().endswith(('.json','.kmb','.kmx','.dll','.npz','.zip')) for f in records)
    manifest=''.join(digest(b)+'  '+f+'\n' for f,b in records.items())
    records['MANIFEST.sha256']=manifest.encode()
    with zipfile.ZipFile(out,'w') as z:
        for f,b in records.items():z.writestr(zipfile.ZipInfo(f,(2026,12,26,0,0,0)),b,compress_type=zipfile.ZIP_DEFLATED)
    sha=digest(out.read_bytes());print('source',len(records),out.stat().st_size,sha,flush=True)
    (root/'source.zip.sha256').write_text(sha+'  source.zip\n')
    if len(sys.argv)>1:
        target=root/sys.argv[1]
        assert target.parent==root and not target.exists()
        with zipfile.ZipFile(out) as z:z.extractall(target)
        assert all((target/f).read_bytes()==b for f,b in records.items())
        print('extracted and verified',target,flush=True)
if __name__=='__main__':make()

