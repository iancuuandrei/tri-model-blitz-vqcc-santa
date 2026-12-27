#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A fast dependency-free integrity test. Run after the build or the three official salts."""
import ast, functools, itertools, json, os, sys
from pathlib import Path
from generator import ROOT,BASE_SHA,ARCHIVE,ARCHIVE_SHA,sha,check,simplify,lower_debt

def carry_comparison():
    sources=Path(os.environ.get('VQCC_REFS',ROOT.parents[2]/'00-alphaevolve-arena/research/sota_repos'))
    path=sources/'google-vqcc-compilers/src/invsqrt_compiler.py'
    # The pure DP is independent of the Cirq frontend. Execute the exact function
    # definition including its cache decorator, without importing optional Cirq.
    body=ast.parse(path.read_text(encoding='utf-8'))
    fn=next(f for f in body.body if isinstance(f,ast.FunctionDef) and f.name=='_tiled_inc_plan')
    env={'lru_cache':functools.lru_cache}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),env)
    rows=[]
    for r in range(6,12):
        for p in (1,2,3,4,5,6):
            cost,c=env['_tiled_inc_plan'](r,p)
            rows.append(dict(bits=r,clean=p,ccx=cost if cost<10**9 else None,first_chunk=c))
    summary=dict(source=sha(path),function=fn.name,unit='static CCX for a clean controlled increment, not a division score',rows=rows)
    (ROOT/'analysis/google_increment.json').write_text(json.dumps(summary,indent=2)+'\n')

def main():
    report=json.loads((ROOT/'output/build.json').read_text())
    check(sha(ROOT/'output/invsqrt.kmb')==report['kmb_sha256'],'binary digest')
    check(sha(ROOT/'output/invsqrt.kmx')==report['kmx_sha256'],'text digest')
    check(report['source_archive']==ARCHIVE_SHA and report['source_built_parent']==BASE_SHA,'lineage')
    if ARCHIVE.exists():check(sha(ARCHIVE)==ARCHIVE_SHA,'archive digest')
    for x,y,z,t,c in itertools.product((0,1),repeat=5):
        d=(x^y)&t
        e=(y^z)&t
        start=(y&c)^(z&t)^(z&c)
        via_six=start^(y&d)^(z&d)^(x&e)
        via_four=start^(y&e)
        check(via_four==via_six==(((y^z)&c)^((y|z)&t)),'bad carry polynomial')
    if (ROOT/'build/v155/invsqrt.kmx').exists():
        parent=(ROOT/'build/v155/invsqrt.kmx').read_text().splitlines()
        body,meta=lower_debt(parent[23:])
        reduced,counts=simplify(body)
        check(reduced==(ROOT/'output/invsqrt.kmx').read_text().splitlines()[23:],'non-reproducible lowering')
        check(meta==report['phase_repair'] and counts==report['removed'],'incorrect operation counts')
        check(simplify(reduced)==(reduced,{}),'cancellation pass not at a fixed point')
    check(simplify(['CX q1 q2','CX q3 q2','CX q1 q2'])[0]==['CX q3 q2'],'missed commuting pair')
    for o in ['CX q2 q3','X q1','CZ q2 q4','HMR q3 b9','PUSH_CONDITION if b4','CX q1 q2 if b0']:
        seq=['CX q1 q2',o,'CX q1 q2']
        check(simplify(seq)[0]==seq,'unsafe movement over '+o)
    screen=json.loads((ROOT/'analysis/alloutcome.json').read_text())
    check(screen['n_rows']==3133452 and screen['child']==report['kmx_sha256'][:12] and
          screen['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES' and all(r['equivalent'] for r in screen['runs']),'bad screen')
    official=ROOT/'output/official/summary.json'
    if official.exists():
        d=json.loads(official.read_text())
        check(all(r['status']=='PASS' and r['verified_shots']==200540928 and
                  r['circuit_sha256']==report['kmb_sha256'] for r in d['runs']),'bad official run')
        print('official runs',len(d['runs']),'complete',d['complete'],'worst score',d['worst'])
    if '--full' in sys.argv:
        check(official.exists() and d['complete'] and len({r['salt'] for r in d['runs']})==3 and
              d['total_shots']==601622784,'incomplete certification')
    if (ROOT/'best/output/build.json').exists():
        from oriented import complement
        out=ROOT/'best/output'
        best=json.loads((out/'build.json').read_text())
        cal=json.loads((ROOT/'analysis/polished.json').read_text())
        check(best['control_sha256']==report['kmb_sha256'] and sha(out/'invsqrt.kmb')==best['kmb_sha256'] and
              sha(out/'invsqrt.kmx')==best['kmx_sha256'],'best artifact mismatch')
        check(sha(ROOT/'analysis/polished.json')==best['calibration_sha256'] and
              complement((ROOT/'output/invsqrt.kmx').read_text(),cal['units'])==(out/'invsqrt.kmx').read_text(),
              'calibration drift')
        sc=json.loads((ROOT/'best/analysis/alloutcome.json').read_text())
        check(sc['n_rows']==3133452 and sc['child']==best['kmx_sha256'][:12] and
              sc['parent']==best['comparator_kmx_sha256'][:12] and sc['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES'
              and not sc['targets_skipped'] and not sc['uncovered_targets'],'best screen')
        if '--full' in sys.argv:
            r=json.loads((out/'official/summary.json').read_text())
            check(r['complete'] and len({x['salt'] for x in r['runs']})==3 and r['total_shots']==601622784 and
                  all(x['status']=='PASS' and x['verified_shots']==200540928 and x['circuit_sha256']==best['kmb_sha256']
                      for x in r['runs']),'incomplete optimized measurement')
            print('best official runs',len(r['runs']),'worst score',r['worst'])
        print('best PASS',best['kmb_sha256'],best['operations'],'operations')
    if '--compare' in sys.argv:carry_comparison()
    print('PASS',report['kmb_sha256'],report['operations'],'operations')
if __name__=='__main__':main()
