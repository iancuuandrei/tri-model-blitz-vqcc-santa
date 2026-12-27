# SPDX-License-Identifier: Apache-2.0
"""Collect only the standalone production paths and their reproducible checks."""
import sys,os,zipfile,hashlib,subprocess,tempfile,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(x).hexdigest()
def get(key):return (ROOT/key).read_text(encoding='utf-8-sig')
def write(key,v):(ROOT/key).write_bytes(v.encode('utf8'))
def missing(s,start,end):
    i=s.index(start);j=s.index(end,i+1)
    return s[:i]+s[j:]
def makezip(fname,table):
    p=ROOT/fname
    with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as f:
        for name,value in sorted(table.items()):
            h=zipfile.ZipInfo(name,(2026,12,26,0,0,0));h.create_system=3
            h.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
            f.writestr(h,value,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    digest=sha(p.read_bytes())
    write(fname+'.sha256',digest+'  '+fname+'\n')
    print(fname,p.stat().st_size,digest,flush=True)
    return p
def source():
    files='''build binary core front folded precision14 stream numeric hsearch oracle bm program 
        logic prefix scale rare rankfit class_opt residue nested router lanes endpoint
        affine_erase clifford proof_rewrites branches domain activation certify ledger
        formulae polynomial angles verify_logic
        find_support survey screen searchfit study14
        vendor/root vendor/norm_root vendor/imodel vendor/invsqrt_fc_arith
        vendor/invsqrt_fc_kit vendor/invsqrt_fc_narrow vendor/invsqrt_fw_chiprog'''.split()
    text={p+'.py':get(p+'.py') for p in files}
    text['rebuild.py']=get('replay_release.py')
    text['reproduce.ps1']=get('replay.ps1')
    text['check.sh']=get('check.sh')
    text['screen.cpp']=get('screen.cpp')
    # Drop unrelated legacy paths from the vendored arithmetic.
    sp='# SPDX-License-Identifier: Apache-2.0\n'
    s=text['vendor/imodel.py']
    s=sp+'"""Continued root and odd division, extracted from the model credited in NOTICE."""\nimport numpy as np\nMAX_X=3133452\nSPECIAL={}\n\n'+s[s.index('def norm_root('):s.index('def ho_ideal(')]
    s=missing(s,'def div1_exact(','def div2_dividend(')
    s=missing(s,'def div2_exact(','def quotient(')
    text['vendor/imodel.py']=s
    s=text['vendor/invsqrt_fw_chiprog.py']
    text['vendor/invsqrt_fw_chiprog.py']=sp+'"""Extracted product scheduling and emission. See NOTICE."""\nimport heapq\n\n'+s[s.index('def _deps('):s.index('def emit_uncompute(')]
    p='vendor/invsqrt_fc_narrow.py'
    s=missing(text[p],'_R32 = {}','def narrow_path(').split('def _test(')[0]
    text[p]=s.replace('_r32_mainline(L, C)','narrow_path(L,C)')
    s=get('h1.py')
    text['h1.py']=sp+'"""Reversible folding of the high magnitude digits."""\n'+s[s.index('def fold('):s.index('def upper(')]
    text['folded.py']=text['folded.py'].replace('from h1 import fold,upper','from h1 import fold')
    text['rare.py']=sp+'"""Boolean projection primitives."""\nfrom core import *\nfrom logic import *\nfrom functools import lru_cache\n\n'+text['rare.py'].split('def cols(')[1].split('def vars_for(')[0].join(['def cols(',''])+text['rare.py'][text['rare.py'].index('def cheby('):]
    text['rankfit.py']=text['rankfit.py'].replace('from rare import synth,cols','from rare import cols')
    text['numeric.py']=missing(text['numeric.py'],'def load():','def main(')
    s=missing(text['program.py'],'            if False:', '            # m7 w23.')
    text['program.py']=s.split('def check():')[0]
    s=text['formulae.py']
    s=missing(s,'@graph\ndef lift(', '# Shannon')
    s=missing(s,'# Six-bit cofactor','projection_order = ')
    text['formulae.py']=s
    s=text['searchfit.py'].split('def words(')[0]
    s=s.replace('from delta import model','').replace('else: a,b,_,c=model(x,int(tag[0]),int(tag[1]),int(tag[2]))','else: raise ValueError(tag)')
    text['searchfit.py']=s+'\n'+text['searchfit.py'].split('def charge(')[1].split('def eval_bits(')[0].join(['def charge(',''])
    text['screen.py']=text['screen.py'].split('def run():')[0]
    text['survey.py']=text['survey.py'].split('def run():')[0]
    text['lanes.py']=sp+'"""Basis orientation for scale tests."""\nfrom contextlib import contextmanager\n\n'+text['lanes.py'][text['lanes.py'].index('@contextmanager'):text['lanes.py'].index('def xor_set(')]
    for name in ['rare','bm','front','scale','folded','precision14','hsearch','class_opt','rankfit','prefix','stream','core','router','affine_erase']:
        p=name+'.py'
        text[p]=text[p].split('if __name__')[0] if name!='front' else text[p].split('\nif __name__')[0]
    text['front.py']=missing(text['front.py'],'        if __name__ ==','    sig[18] =')
    text['hsearch.py']=text['hsearch.py'].split('def carrytest')[0]
    text['rankfit.py']=text['rankfit.py'].split('def search(')[0]
    text['class_opt.py']=text['class_opt.py'].split('def run():')[0]
    text['stream.py']=text['stream.py'].split('def vadd(')[0]
    text['core.py']=text['core.py'].split('def test(')[0]
    text['bm.py']=missing(text['bm.py'],'def dirty(','def mainstage(')
    for k,s in text.items():
        if k.endswith('.py'):compile(s,k,'exec')
    for f in ['NOTICE','LICENSE']:
        text[f]=get(f)
    for doc in ('readme','method'):
        dst=doc.upper()+'.md'
        text[dst]=get('release_'+doc+'.md')
        write(dst,text[dst])
    names=['output/'+n for n in ('invsqrt.kmb','invsqrt.kmx','parent.kmx')]
    text['expected.sha256']=''.join(sha((ROOT/n).read_bytes())+'  '+n+'\n' for n in names)
    write('expected.sha256',text['expected.sha256'])
    blobs={k:(s.rstrip()+'\n').encode('utf-8') for k,s in text.items()}
    for p in (ROOT/'LICENSES').rglob('*'):
        if p.is_file():blobs[p.relative_to(ROOT).as_posix()]=p.read_bytes()
    assert not any(n.endswith(('.kmb','.kmx','.dll','.exe','.npz','.zip','.json')) for n in blobs)
    blobs['MANIFEST.sha256']=''.join(sha(b)+'  '+k+'\n' for k,b in sorted(blobs.items())).encode()
    return makezip('source.zip',blobs)

def verify():
    p=ROOT/'source.zip'
    dest=Path(tempfile.mkdtemp(prefix='isolated-',dir=ROOT/'tmp'))
    print('isolated',dest,flush=True)
    with zipfile.ZipFile(p) as f:
        assert all((dest/k).resolve().is_relative_to(dest) for k in f.namelist())
        f.extractall(dest)
    (dest/'tmp').mkdir()
    env=dict(os.environ,PYTHONHASHSEED='384',PYTHONDONTWRITEBYTECODE='1',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
        TEMP=str(dest/'tmp'),TMP=str(dest/'tmp'))
    env.pop('PYTHONPATH',None)
    r=dict(source_sha256=sha(p.read_bytes()),isolated=str(dest),interpreter=sys.version,files={})
    for cmd in [['rebuild.py','manifest'],['verify_logic.py'],['build.py','--folder','output'],['ledger.py','output'],['rebuild.py']]:
        subprocess.run([sys.executable,'-B']+cmd,cwd=dest,env=env,check=True)
    for n in ['invsqrt.kmb','invsqrt.kmx','parent.kmx']:
        a=(dest/'output'/n).read_bytes()
        assert a==(ROOT/'output'/n).read_bytes()
        r['files'][n]=dict(bytes=len(a),sha256=sha(a))
    r['identical']=True
    write('output/isolated.json',json.dumps(r,indent=2)+'\n')
    print(r,flush=True)

def evidence():
    def read(q):return json.loads(get('output/'+q+'.json'))
    v=read('vqk');a=read('alloutcome');b=read('measurement_proof');d=read('domain')
    f=read('affine_proof');h=read('isolated');s=read('stages')
    assert v['status']=='PASS' and v['failed_shots']==0 and v['num_qubits']==36
    assert a['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES' and not a['targets_skipped'] and not a['uncovered_targets']
    assert v['verified_shots']==a['n_rows']==b['domain']==d['rows']==f['rows']==3133452
    assert v['circuit_sha256']==s['kmb_sha256']==h['files']['invsqrt.kmb']['sha256']
    assert v['circuit_sha256']==sha((ROOT/'output/invsqrt.kmb').read_bytes())
    kmx=sha((ROOT/'output/invsqrt.kmx').read_bytes())
    assert kmx==b['kmx_sha256']==d['kmx_sha256']==f['kmx_sha256']==h['files']['invsqrt.kmx']['sha256']
    assert a['child']==kmx[:12] and a['parent']==sha((ROOT/'output/parent.kmx').read_bytes())[:12]
    assert v['min_margin_units']==d['margin'] and not d['phase_mismatches'] and not d['mask_mismatches']
    assert h['identical'] and h['source_sha256']==sha((ROOT/'source.zip').read_bytes())
    paths=['README.md','METHOD.md','NOTICE','LICENSE','source.zip','source.zip.sha256','expected.sha256']
    paths.extend('output/'+v for v in ['invsqrt.kmx','invsqrt.kmb','parent.kmx','build.json','stages.json','domain.json','vqk.json','measurement_proof.json','alloutcome.json','affine_proof.json','isolated.json'])
    for t in ['norm1','s14proof','group2','pairs','lift3','experiment14','experiment14_single']:
        paths.extend(t+'/'+v for v in ['build.json','vqk.json'])
    paths.append('baseline/build.json')
    paths.append('verification.json')
    makezip('evidence.zip',{f:(ROOT/f).read_bytes() for f in paths})
    paths.extend(['evidence.zip','evidence.zip.sha256'])
    write('SHA256SUMS.txt',''.join(sha((ROOT/n).read_bytes())+'  '+n+'\n' for n in sorted(paths)))
    for n in ['source.zip','evidence.zip']:
        with zipfile.ZipFile(ROOT/n) as arc:
            assert arc.testzip() is None
            assert len(arc.namelist())==len(set(arc.namelist()))
            assert all((ROOT/f).resolve().is_relative_to(ROOT) for f in arc.namelist())
            print('verified',n,len(arc.namelist()),flush=True)
if __name__=='__main__':
    for action in sys.argv[1:]:
        {'source':source,'verify':verify,'evidence':evidence}[action]()
