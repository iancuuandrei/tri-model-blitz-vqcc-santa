# SPDX-License-Identifier: Apache-2.0
"""Make a deterministic source and evidence archive. No compiled circuits or executables."""
from pathlib import Path
import hashlib,json,zipfile,sys,ast
from collections import Counter
ROOT=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n',encoding='utf-8')
def main():
    src=ROOT/'stack'
    init=load(src/'input.json')
    init.pop('archive',None)
    init['kickmix_engine_version']='0.6.0'
    init['external_repositories']=['acceleratorer-vqcc','manwithacat-voodoo','manwithacat-tools','manwithacat-kickmix-engine','google-vqcc-compilers']
    save(ROOT/'source-inputs.json',init)
    result=load(ROOT/'dqi.resources.json')
    check=load(ROOT/'recheck.resources.json')
    assert result['sha256']==check['sha256']=='b8f18d1a7b9247cafe3a6f90808fcd7e037ceafd2aae5f83a380d621e6e07cbb'
    assert result['stages']==check['stages']
    assert load(ROOT/'basis/out.resources.json')['sha256']==load(src/'local/out.resources.json')['sha256']
    save(ROOT/'rebuild-proof.json',dict(raw=load(src/'full.resources.json')['sha256'],jets=load(src/'local/jet.resources.json')['sha256'],baseline=load(src/'local/out.resources.json')['sha256'],original=result['sha256'],regenerated=check['sha256'],identical_stage_ledger=True,bytes=(ROOT/'dqi.kmb').stat().st_size))
    events=load(src/'events.json');stages={}
    for st in ('converter','converter_return'):
        c=Counter();peak=0
        for stage,op,q,w,path,n in events:
            if stage==st:c[op]+=n;peak=max(peak,q)
        t=sum(c[k] for k in ('ccx','cswap','ccz','init_and'))
        assert t=={'converter':42768,'converter_return':47755}[st]
        stages[st]=dict(T_raw=t,counts=c,peak_at_events=peak,measurements=c['hmr']+c['del_and'])
    save(ROOT/'trace-summary.json',stages)
    # The source release uses a stable flat layout and preserves the vendor notices.
    files=set()
    for pat in ['notices/*','basis/*.json','*.cpp','*.rs','*.c','search/*.json','search/*.in','search/*.log','search/*.low','search/*.csv']:
        files.update(p for p in ROOT.glob(pat) if p.is_file())
    names='''LICENSE NOTICE PROOFS.md CONVERTER.md REBUILD-NATIVE.md README.md
    prepare init_stack stack_config wave3_config adapt meter_ops instrumentation source_cache stack_core fusion_core
    scalar_events gap_kernels phase6 phase_lift neon_kernels polarized_gf16_kernels mode_scan charts converter coupled
    symmetry extract_factor_order inverse19 jet_macros test_arithmetic local_lower apply_jet post specialize clean_slots
    sat_prove_polarized_gf16_r5 sat_polarized_gf64_and_sqpair account validate stage_delta prescreen gen_inputs
    smoke wide_sim tensor pair67 lower_pair test_pair67 test_coupled_direct direct_sat depth2 walk bound distance orbit
    orbit_seeds lift64 verify_lifts charges67.csv charges70.csv
    profile package_source audit_result result.json env.sh scope.sh heap.sh depthcheck.sh certify.sh verify_official.ps1 fresh.ps1
    engine.ps1 replay.ps1 tower_terms.json gf64_layout.json pair67-proof.json mixed.json
    source-inputs.json trace-summary.json rebuild-proof.json ops67.csv ops70.csv ops67.json ops70.json stage-delta.csv
    dqi.bindings.json dqi.resources.json recheck.resources.json'''.split()
    for name in names:
        p=ROOT/name
        if not p.is_file():p=p.with_suffix('.py')
        assert p.is_file(),p
        files.add(p)
    # Close any additional local Python dependencies of the selected compiler.
    again=True
    while again:
        again=False
        for p in list(files):
            if p.suffix!='.py':continue
            for node in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'))):
                for name in ([node.module] if isinstance(node,ast.ImportFrom) else [x.name for x in node.names] if isinstance(node,ast.Import) else []):
                    if name:
                        q=ROOT/(name.split('.')[0]+'.py')
                        if q.exists() and q not in files:files.add(q);again=True
    packed={p.relative_to(ROOT).as_posix():p for p in files}
    for path in (ROOT/'receipts').rglob('*'):
        if path.is_file() and path.suffix in ('.log','.txt','.json'):packed['evidence/'+path.relative_to(ROOT).as_posix()]=path
    for fn in ['events.json','stages.json','emission.log','emission-rss.txt','fusion_counts.json','jet.json','full.resources.json','lowering.json','jet-macros.log','local/jet.resources.json','local/out.resources.json']:
        packed['evidence/'+fn]=src/fn
    for fn in ['fresh.log','depth-preflight.log','official-capped.log','official-resume.log','official-recovery.log','official-postboot.log','wide.log','engine.log','sat.log','coupled.log','orbit.log','depth.log','bound.log','walk.log','lift-complete.log','stage-guard.log']:
        if (ROOT/fn).is_file():packed['evidence/'+fn]=ROOT/fn
    dest=ROOT/'source.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        def entry(name,s):
            info=zipfile.ZipInfo(name,(2026,12,26,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16
            z.writestr(info,s)
        digests=[]
        for key,p in sorted(packed.items()):
            assert p.suffix not in ('.kmb','.kmx','.dll','.so','.exe','.pyd','.bin','.zip')
            s=p.read_bytes()
            entry(key,s);digests.append(hashlib.sha256(s).hexdigest()+'  '+key)
        entry('SOURCE-SHA256SUMS.txt',('\n'.join(digests)+'\n').encode())
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        for line in z.read('SOURCE-SHA256SUMS.txt').decode().splitlines():
            h,k=line.split('  ',1);assert hashlib.sha256(z.read(k)).hexdigest()==h
    paths=[dest]+[ROOT/f for f in ('stage-delta.csv','charges67.csv','charges70.csv','recheck.resources.json','dqi.resources.json','PROOFS.md','CONVERTER.md','README.md','result.json','rebuild-proof.json')]+sorted((ROOT/'receipts').rglob('*.json'))
    (ROOT/'SHA256SUMS.txt').write_text(result['sha256']+'  dqi.kmb\n'+check['sha256']+'  recheck.kmb\n'+''.join(sha(p)+'  '+p.relative_to(ROOT).as_posix()+'\n' for p in paths))
    print('archive',len(packed),dest.stat().st_size,sha(dest))
if __name__=='__main__':main()
