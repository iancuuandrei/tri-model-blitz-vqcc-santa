# SPDX-License-Identifier: Apache-2.0
"""Run the supplied diagnostics as a separate cross-check, with exclusive outputs."""
from pathlib import Path
import sys,subprocess,hashlib,time,os,json
BASE=Path(__file__).resolve().parents[1]

from budget import PROJECT, check_rss,sha
ROOT=Path(__file__).resolve().parent
LAB=ROOT/'lab'

S73=PROJECT/'sota_strike/santa_astra73_shared_dag_sub122k'
P=PROJECT/'data/official/puzzles.csv'
A=S73/'submission_best_frontier.csv'
B=S73/'submission_from_scratch.csv'
F=S73/'family.json'
ANA=PROJECT/'sota_strike/santa_astra_ultra_research_118k/results/anatomy.csv'
V=PROJECT/'target/release/elf-calc.exe'
INPUTS=[P,A,B,F,ANA,LAB/'pilot_B.csv',V]
def main(out):
    assert out.resolve().is_relative_to(ROOT)
    out.mkdir(exist_ok=False)
    hashes={str(p):sha(p) for p in INPUTS}
    data=[];started=time.perf_counter()
    for k in ('TEMP','TMP','TMPDIR'):os.environ[k]=str(out)
    def launch(title,args):
        p=subprocess.run(list(map(str,args)),cwd=out,capture_output=True,encoding='utf-8',errors='replace')
        (out/(title+'.log')).write_text(p.stdout+'\n'+p.stderr,encoding='utf-8')
        print(title,p.returncode,p.stdout.splitlines()[0][:175] if p.stdout else p.stderr[:320],flush=True)
        data.append(dict(title=title,cmd=list(map(str,args)),returncode=p.returncode))
        assert not p.returncode,p.stderr
    def lab(t,name,*args):
        bootstrap='import runpy,sys;sys.path[:0]=[sys.argv[1],sys.argv[2]];import budget;sys.argv=sys.argv[3:];runpy.run_path(sys.argv[0],run_name="__main__");from budget import PROJECT, check_rss;print("peak_bytes",check_rss())'
        launch(t,[sys.executable,'-I','-B','-c',bootstrap,ROOT,LAB,LAB/(name+'.py'),*args])
    lab('toy','witness')
    for k,C in [('B',B),('A',A)]:
        launch('verify_'+k,[V,'verify','--input',P,'--submission',C])
        lab('raw_'+k,'cone_audit',C,F,'--out','raw_'+k+'.csv','--cones','cones_'+k+'.csv')
        lab('pinned_'+k,'cone_audit',C,F,'--puzzles',P,'--out','pinned_'+k+'.csv','--cones','pinned_cones_'+k+'.csv')
        lab('edges_'+k,'cone_audit',C,F,'--edges')
    lab('split','pilot',B,F,'pilot_B_regenerated.csv')
    assert (out/'pilot_B_regenerated.csv').read_bytes()==(LAB/'pilot_B.csv').read_bytes()
    lab('control','structural_control',B,F)
    lab('matched','paired','cones_A.csv','cones_B.csv')
    lab('historical','crosscheck','cones_B.csv',ANA)
    assert hashes=={str(p):sha(p) for p in INPUTS}
    m=dict(hashes=hashes,cmds=data,seconds=time.perf_counter()-started,python=sys.version,peak=check_rss())
    (out/'replay_manifest.json').write_text(json.dumps(m,indent=2)+'\n')
if __name__=='__main__':main(ROOT/(sys.argv[1] if len(sys.argv)>1 else 'replay'))
