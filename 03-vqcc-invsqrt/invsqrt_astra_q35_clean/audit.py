# SPDX-License-Identifier: Apache-2.0
"""Run manwithacat qhdl and independently check the live profile with Google's sweep."""
import sys, os, json, traceback, contextlib, csv, hashlib, shutil
from pathlib import Path
assert sys.flags.isolated and sys.flags.dont_write_bytecode, "run with python -IB"
ROOT=Path(__file__).resolve().parent
S=Path(os.environ.get("S",ROOT.parents[2]/"00-alphaevolve-arena/research/sota_repos"))
sys.path[:0]=[str(S/"manwithacat-tools/scripts"),str(S/"google-vqcc-compilers/src")]
os.environ.update(QHDL_WORK=str(ROOT/'analysis/qhdl'),QHDL_OUTPUTS=str(ROOT/'analysis'),
                  QHDL_INVSQRT_REF_CACHE=str(ROOT/'analysis/reference.npz'),
                  QHDL_OFFICIAL_ROOT=str(ROOT.parents[1]/'data/official'),QHDL_KICKMIX_PYTHON=sys.executable)
import qhdl
import numpy as np
from register_allocator import RegisterSpan,max_live_qubits
def run(path,out,extra):
    out.mkdir(exist_ok=True,parents=True)
    sha0=hashlib.sha256(path.read_bytes()).hexdigest()
    if path.suffix=='.kmb' and path.with_suffix('.kmx').exists():
        # A text/binary pair from the same generator. Cross-check binary op count.
        pair=path.with_suffix('.kmx')
        import qhdl_bitsim as B, qhdl_kmb as K
        assert len(B.parse_kmx(pair)[0])==len(K.read(str(path)).op_types)
        loc=Path(os.environ['QHDL_WORK'])/sha0[:12]
        loc.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(pair,loc/'circuit.kmx')
    for action in ['open','peak','schedule plateaus','exec','schedule repairs','measure-first','measure-out --dry-run','recolour']+extra:
        if path.suffix=='.kmx' and action=='recolour': continue
        args=action.split()+['-c',str(path)]
        name=action.split(' --')[0].replace(' ','_')
        with (out/(name+'.json')).open('w',encoding='utf-8') as f, (out/(name+'.log')).open('w',encoding='utf-8') as err:
            with contextlib.redirect_stdout(f),contextlib.redirect_stderr(err):
                try: code=qhdl.main(args)
                except (SystemExit,Exception):
                    traceback.print_exc(file=err)
                    code=3
        d=(out/(name+'.json')).read_text(encoding='utf-8')
        print(action,code,d.splitlines()[0][:235] if d else (out/(name+'.log')).read_text()[-160:],flush=True)
        if name=='open' and code: raise RuntimeError(d)
    sha=json.loads((out/'open.json').read_text())['circuit_sha']
    ws=Path(os.environ['QHDL_WORK'])/sha[:12]
    prof=np.load(ws/'profile.npy')
    with (ws/'intervals.tsv').open() as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    print('intervals',rows[:1],flush=True)
    start=next(k for k in ('start','first','lo','birth','start_op') if k in rows[0])
    stop=next(k for k in ('end','last','hi','death','end_op','stop') if k in rows[0])
    spans=[RegisterSpan(str(j),1,int(row[start]),int(row[stop])+1) for j,row in enumerate(rows)]
    peak=max_live_qubits(spans)
    assert peak==int(prof.max()),(peak,prof.max())
    summary=dict(sha=sha,google_live_bound=peak,intervals=len(rows),levels={})
    for level in range(35,peak+1):
        above=prof>=level
        runs=np.flatnonzero(np.diff(np.r_[False,above,False])).reshape(-1,2)
        summary['levels'][level]=dict(operations=int(above.sum()),runs=len(runs),ranges=runs.tolist())
    (out/'levels.json').write_text(json.dumps(summary,indent=2))
    print('peak',peak,flush=True)
    measured=path.with_name('vqk-'+path.stem+'.json')
    if path.name=='invsqrt.kmb' and (path.parent/'official/verify_0.json').is_file():measured=path.parent/'official/verify_0.json'
    if measured.exists():
        import qhdl_avenues as A, qhdl_exec as X, qhdl_window as W
        # The CLI's ranking requires a recorded macOS report. Use the same
        # internal scanner with an explicit matching vqk or Linux verifier
        # receipt. Window savings remain analytical upper bounds.
        v=json.loads(measured.read_text())
        assert v['circuit_sha256']==sha and v['status']=='PASS'
        ops,_,xq=B.parse_kmx(path.with_suffix('.kmx'))
        data=json.loads((ws/'exec/exec_seed1.json').read_text())
        costs=A.op_costs(ops,data['sampled'],data['zpow_sampled'],data['rows'],v['rotation_eps'],X)
        liveness=W.Liveness(ops)
        runs=A.value_runs(ops)
        found,capped,timed=A.scan_windows(ops,liveness,xq,runs)
        rows=A.build_rows(ops,liveness,xq,found,v['toffoli_equivalent'],v['num_qubits'],A.load_ledger(),sha[:12],refine=24)
        open_,closed,broad,gap0,pos,reps=A.rank(rows)
        price_source='official verifier default salt, local' if measured.name=='verify_0.json' else 'vqk, one shot per x, unofficial'
        avenues=dict(method='qhdl_avenues.scan_windows/build_rows/rank',pricing=price_source,
                     charge_sampled=sum(costs),charge_vqk=v['toffoli_equivalent'],sha=sha,windows=len(rows),runs=len(runs),
                     skipped_by_cap=len(capped) if isinstance(capped,list) else capped,timed_out=timed,
                     top=[A.public_row(r,v['toffoli_equivalent']) for r in open_[:20]],
                     repeated=[{k:r[k] for k in ('ops','toffoli','lb','gap','multiplicity','sites')} for r in reps[:24]])
        if measured.name=='verify_0.json':avenues['charge_official']=avenues.pop('charge_vqk')
        (out/'avenues.json').write_text(json.dumps(avenues,indent=2,default=int))
        print('avenues',len(rows),len(open_),len(closed),flush=True)
if __name__=='__main__': run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(),sys.argv[3:])
