# SPDX-License-Identifier: Apache-2.0
"""Native Windows entry point for the 1219 x 75, brot=7, J=5 experiments.
Call from a clean directory containing the source and numerical NPZ inputs."""
from pathlib import Path
import json,sys,os,subprocess,shutil,hashlib
import numpy as np
from archive import package,dump,sha
os.environ.update(TEMP=os.getcwd(),TMP=os.getcwd(),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def invoke(script,*args,extra=None):
    cmd=[sys.executable,'-B','-u',script+'.py',*map(str,args)]
    print(*cmd,flush=True)
    subprocess.run(cmd,check=True,env={**os.environ,**(extra or {})})
def compile_table(source,name,optimized=False):
    from planes import Dataset,CODED,targets,span
    source=Path(source).resolve()
    data=dict(np.load(source,allow_pickle=False));w=data['angle_words']
    assert w.shape==(1219,75) and w.dtype.kind in 'iu' and 0<=w.min()<=w.max()<128
    assert data['tree_edges'].shape==(75,2)
    root=Path('work_'+name);root.mkdir()
    p=root/'bank47';q=root/'bank38'
    kinds=[Dataset(w,k).b for k in range(15)]
    # Check the data-dependent quotient before taking the specialized path.
    # No external profile or binary cover is an input.
    specialized=all(kinds[k] in (23,24) if k in CODED else kinds[k]==30 for k in range(15))
    if specialized:
        for k in set(range(15))-set(CODED):
            t=targets(w,k)
            if len(span([v for j,v in enumerate(t) if j%7!=6]))!=30:specialized=False
            if k and any(t[i]!=t[i-1] for i in range(6,35,7)):specialized=False
    def emit(src,folders):
        invoke('emit',src,name,*folders)
    try:
        if specialized:
            if optimized and set(('U','W','H2_I')).issubset(data) and data['W'].shape==(9,127,45):
                invoke('synth',source,p,2)
                table=p/'factor.npz'
            else:
                invoke('stratified',p,3,extra={'FIXED':'1','LOAD_NPZ':str(source)})
                table=source
            invoke('all38',table,q)
            if optimized and table!=source:
                lock=root/'pinned'
                nextbank=root/'right'
                low=root/'mixed'
                final=root/'joined'
                try:
                    invoke('freeze','prepare',table,lock)
                    invoke('rightsearch',lock/'factor.npz',nextbank,10)
                    if not (nextbank/'factor.npz').is_file():raise ValueError('no matching right cache')
                    invoke('morecache',lock,low,11,28,5,7,1237,3)
                    if not (low/'coupled.plan').is_file():raise ValueError('missing joint solution')
                    invoke('bond',p,q,low,lock,nextbank,final)
                    def price(folders):
                        return sum(sum(x.startswith('s ')for x in file.read_text().splitlines())for folder in folders for file in folder.glob('angle_k_*.plan'))
                    if price([final])<price([p,q]):table=final/'factor.npz'
                except (ValueError,subprocess.CalledProcessError) as exc:
                    print('Keeping the complete preliminary construction',exc,flush=True)
                if table==final/'factor.npz':emit(table,[final])
                else:emit(table,[p,q])
            else:emit(table,[p,q])
    except subprocess.CalledProcessError:
        print('Specialized solver did not finish. Using general synthesis from the original table.',flush=True)
        specialized=False
    if not specialized:
        # General four/seven path for arbitrary compatible integer tables.
        alt=root/'generic'
        invoke('generic',source,alt)
        emit(source,[alt])
    out=dict(np.load(Path(name)/'submission.npz'))
    if not optimized or not specialized:
        assert data.keys()==out.keys() and all(np.array_equal(out[k],a)for k,a in data.items())
    receipt=package(name)
    dump(root/'run.json',dict(input_sha256=sha(source),profile=kinds,specialized=specialized,
        optimized=optimized,ccx=receipt['ccx_pass'],files=receipt['sha256']))
    return receipt
def compare(name,ref):
    ref=json.loads((Path(ref)/(name+'.receipt.json')).read_text())
    hashes={p.name:sha(p) for p in Path(name).iterdir()if p.is_file()}
    assert len(hashes)==16 and hashes==ref['sha256']
    assert sha(name+'.zip')==ref['zip_sha256']
    dump(name+'.rebuild.json',dict(name=name,matched=16,member_sha256=hashes,archive_sha256=sha(name+'.zip'),archive_match=True))
    print('IDENTICAL',name,16,flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python with assertions enabled')
    mode=sys.argv[1]
    if mode=='compare':
        for name in sys.argv[3:]:compare(name,sys.argv[2])
    elif mode=='compile':compile_table(sys.argv[2],sys.argv[3],'--opt' in sys.argv)
    elif mode=='rebuild':
        invoke('native','cuts','discover_47_spaces','finish','narrow','pad','rank_completion','relation','sieve','solve_47_walsh','subalgebra','wide38','keeper')
        compile_table('guarded.npz','hybrid',True)
        invoke('checkmutations','hybrid')
        invoke('auditdual','guarded.npz','hybrid')
        if '--fixture' in sys.argv:compile_table('fixture.npz','fixture_check')
    else:raise SystemExit('Use rebuild [--fixture], compile input.npz output [--opt], or compare parent names...')
