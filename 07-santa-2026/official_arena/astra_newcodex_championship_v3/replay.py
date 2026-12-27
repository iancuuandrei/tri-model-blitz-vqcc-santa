"""Run a new, isolated replay. The delivered checkpoints are always read-only."""
import os, subprocess, sys, json, argparse, shlex
from pathlib import Path
from ledger import HERE, W, sha
from certify import verify, changes, counts
# Executable revision, name, input and exact search arguments in chronological order.
RECIPE=[
 ('pilot','donor_min',None,'--mode merge'),
 ('pilot','warm_fit',None,'--mode fit --bank 69'),
 ('pilot','initial',None,'--mode repair --rounds 2'),
 ('pilot','pilot','initial','--mode search --model warm_fit.txt --bank 69 --goals 26 --rounds 2 --width 6 --scan 5'),
 ('r1','round1','pilot','--mode search --model warm_fit.txt --bank 72 --goals 26 --rounds 4 --width 7 --scan 4 --seed 81371'),
 ('r1','round1_fit','round1','--mode fit --bank 72'),
 ('r2','refreshed','round1','--mode merge --donor donors/refresh1.csv'),
 ('r2','extracted','refreshed','--mode egraph --donor donors/refresh1.csv --rounds 2'),
 ('r2','round2','extracted','--mode search --donor donors/refresh1.csv --model round1_fit.txt --bank 68 --scan 2 --rounds 1 --width 6 --goals 26 --seed 618331'),
 ('r3','wide','round2','--mode radix --width 42 --rounds 1'),
 ('r3','deep','wide','--mode repair --rounds 1 --depth 1'),
 ('r3','annealed','deep','--mode search --donor donors/refresh1.csv --model round1_fit.txt --bank 63 --scan 3 --rounds 4 --width 10 --goals 34 --seed 134771'),
 ('r4','bridge','annealed','--mode bridge --width 42 --rounds 2 --seed 7654321'),
 ('r5','refreshed2','bridge','--mode merge --donor donors/refresh2.csv'),
 ('r5','swap','refreshed2','--mode walk --width 6 --rounds 18 --seed 1347711'),
 ('r5','refine','swap','--mode egraph --donor donors/refresh1.csv --donor donors/refresh2.csv --donor round1.csv --donor wide.csv --rounds 2 --seed 795747'),
 ('r5','swap2','refine','--mode walk --rounds 42 --width 10 --seed 14893771'),
 ('r5','bridge2','swap2','--mode bridge --rounds 3 --width 180 --seed 6827181'),
 ('r5','deep2','bridge2','--mode repair --rounds 1 --depth 2'),
 ('r5','archived','deep2','--mode merge --donor donors/mitm_archive.csv'),
 ('r5','cross','archived','--mode egraph --donor donors/mitm_archive.csv --donor donors/refresh1.csv --donor donors/refresh2.csv --donor deep.csv --rounds 2 --seed 88883167'),
 ('r6','triples','cross','--mode triples --rounds 20 --width 7 --seed 7659767'),
 ('r6','wider','triples','--mode radix --rounds 1 --width 105'),
 ('r6','polish','wider','--mode triples --rounds 40 --width 9 --seed 8440093'),
 ('r6','restart','polish','--mode triples --rounds 32 --width 13 --seed 979873'),
 ('r6','exchange','restart','--mode bridge --rounds 2 --width 120 --seed 893729'),
 ('r6','finish','exchange','--mode repair --rounds 2 --depth 0'),
]
def replay():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prefix',default='rep')
    parser.add_argument('--from-stage',choices=[r[1] for r in RECIPE],default=RECIPE[0][1])
    parser.add_argument('--until',choices=[r[1] for r in RECIPE],default=RECIPE[-1][1])
    parser.add_argument('--current',action='store_true',help='Use the rebuilt current solver for all stages instead of archived versions')
    args=parser.parse_args()
    assert args.prefix.isalnum() and args.prefix.isascii()
    os.chdir(HERE)
    prefix=args.prefix+'_'
    report=json.loads((HERE/'results_championship_v3.json').read_text())
    assert sha(W)==report['warm_sha256']
    byname={s['stage']:s for s in report['stages']}
    made={};active=False
    for rev,name,source,spec in RECIPE:
        if name==args.from_stage:active=True
        if not active:continue
        exe=HERE/'target/release/championship.exe' if args.current else HERE/(rev+'.exe')
        if not args.current and 'executables' in report:assert sha(exe)==report['executables'][rev]
        suffix='.txt' if name.endswith('_fit') else '.csv'
        dest=prefix+name+suffix
        if Path(dest).exists():raise RuntimeError('Choose a new --prefix to keep '+dest)
        params=[made.get(v,v) for v in shlex.split(spec)]
        base=made.get(source+'.csv',source+'.csv') if source else str(W)
        cmd=[str(exe),*params,'--name',prefix+name,'--threads','6','--start',base]
        print('Running',*cmd,flush=True)
        subprocess.run(cmd,check=True)
        made[name+suffix]=dest
        if suffix=='.csv':
            actual,_=verify(dest);delta=changes(counts(base),counts(dest))
            assert delta['regressed']==0 and actual==delta['score']
            print('Checked',name,delta,flush=True)
            if not args.current:assert sha(dest)==byname[name]['sha256'],name
        elif not args.current: assert sha(dest)==sha(name+suffix),name
        if name==args.until:break
    assert args.until+('.txt' if args.until.endswith('_fit') else '.csv') in made
if __name__=='__main__':replay()
