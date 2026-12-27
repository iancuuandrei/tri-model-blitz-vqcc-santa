# SPDX-License-Identifier: Apache-2.0
"""Run the original qhdl tools on a local clone of their Python scripts. No writes in vendor repos."""
from pathlib import Path
import sys,os,shutil,hashlib,contextlib,json,traceback,csv
ROOT=Path(__file__).resolve().parent
assert sys.flags.isolated and sys.flags.dont_write_bytecode
repos=Path(os.environ.get('S',ROOT.parents[2]/'00-alphaevolve-arena/research/sota_repos'))
tools=repos/'manwithacat-tools'/'scripts'
local=ROOT/'tmp'/'tools'/'scripts'
local.mkdir(exist_ok=True,parents=True)
for path in tools.glob('*.py'):
    target=local/path.name
    if not target.is_file() or path.read_bytes()!=target.read_bytes():shutil.copyfile(path,target)
sys.path[:0]=[str(local),str(repos/'google-vqcc-compilers/src')]
os.environ.update(QHDL_WORK=str(ROOT/'analysis/qhdl'),QHDL_OUTPUTS=str(ROOT/'analysis'),
                  QHDL_INVSQRT_REF_CACHE=str(ROOT/'analysis/reference.npz'),
                  QHDL_OFFICIAL_ROOT=os.environ.get('VQCC_OFFICIAL',str(ROOT.parents[1]/'data/official')),QHDL_KICKMIX_PYTHON=sys.executable)
from register_allocator import RegisterSpan,max_live_qubits
import qhdl
import qhdl_bitsim as B
import qhdl_kmb as K
import numpy as np
def examine(path,actions):
    assert path.is_relative_to(ROOT)
    out=path.parent/'audit'
    out.mkdir(exist_ok=True)
    pair=path.with_suffix('.kmx')
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(B.parse_kmx(pair)[0])==len(K.read(str(path)).op_types)
    ws=Path(os.environ['QHDL_WORK'])/sha[:12]
    ws.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(pair,ws/'circuit.kmx')
    for action in actions:
        action=action.replace('{m}',path.parent.name)
        name=action.split(' --')[0].replace(' ','_')+('_applied' if '--out ' in action else '')
        args=action.split()+['-c',str(path)]
        if '--out' in args:assert (ROOT/args[args.index('--out')+1]).resolve().is_relative_to(ROOT)
        with (out/(name+'.json')).open('w',encoding='utf-8') as f,(out/(name+'.log')).open('w',encoding='utf-8') as log:
            with contextlib.redirect_stdout(f),contextlib.redirect_stderr(log):
                try:code=qhdl.main(args)
                except (SystemExit,Exception):
                    traceback.print_exc(file=log);code=3
        data=(out/(name+'.json')).read_text(encoding='utf-8')
        print(path.parent.name,action,code,data[:400] or (out/(name+'.log')).read_text()[-400:],flush=True)
        if name=='open' and code:raise RuntimeError('open failed')
    prof=np.load(ws/'profile.npy')
    with (ws/'intervals.tsv').open() as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    start=next(k for k in ('start','first','lo','birth','start_op') if k in rows[0])
    stop=next(k for k in ('end','last','hi','death','end_op','stop') if k in rows[0])
    spans=[RegisterSpan(str(j),1,int(row[start]),int(row[stop])+1) for j,row in enumerate(rows)]
    peak=max_live_qubits(spans)
    assert peak==int(prof.max())
    (out/'bound.json').write_text(json.dumps(dict(kmb_sha256=sha,google_live_bound=peak,intervals=len(rows)),indent=2))
if __name__=='__main__':
    for m in (6,5):
        examine(ROOT/'output'/f'm{m}'/'invsqrt.kmb',sys.argv[1:] or ['open','peak','measure-out --dry-run','recolour','windows --size 2 --span 12 --max-inputs 8'])
