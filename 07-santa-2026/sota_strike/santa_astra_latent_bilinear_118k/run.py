"""Reproduce the local search. Run in WSL2 from this directory.
Use 'python3 run.py audit' to certify the retained winners without searching.
"""
import os,subprocess,sys
from pathlib import Path
os.chdir(Path(__file__).parent)
os.environ.update(TMPDIR=str(Path.cwd()),OMP_NUM_THREADS="1",RAYON_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
from campaign import read,write,P,inputs,base,cfg,exe,here
from prioritize import write_jobs
from bounded import shortest
def run(*a,record=None):
    cmd=[str(x) for x in a]
    print(' '.join(cmd),flush=True)
    if record:
        with open(record,'w') as f:subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
    else:subprocess.run(cmd,check=True)
def py(*a,**kw):run(sys.executable,'-B',*a,**kw)
def build():
    for name in ('scan','recover','synth','repack','splice','bounded','check_edges'):
        run('g++','-std=c++20','-march=native','-O3','-pthread',*(['-I'+str(cfg)] if name=='bounded' else []),name+'.cpp','-o',name)
def search():
    if os.name=='nt':raise SystemExit('Run the search under WSL2')
    import resource
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    build()
    py('campaign.py','--prepare','--passes','hyperwalk=0.36 triwalk=0.18','--prefix','base','--threads',2,record='base.log')
    run('./scan','all',1000,record='scan.log')
    run('./check_edges',record='edge_verification.json')
    run('./recover',record='recover.log')
    py('campaign.py','--prefix','pg','--pool','--input','pool_start.csv','--threads',1,'--passes','anneal=0.052',record='pg.log')
    py('pool_ready.py')
    run('./synth',3,1000,1,'fresh',record='synth.log')
    py('campaign.py','--prefix','fr','--input','fresh.csv','--threads',2,'--passes','hyperwalk=0.135 triwalk=0.085','--seed',18059,record='fr.log')
    py('gc_lanes.py','fresh.csv','fresha','--threads',1,'--max',159,'--sec',.13,record='fresha.log')
    py('gc_batch.py','fresh.csv','freshb','--timeout',.72,'--sec',.093,'--threads',1,record='freshb.progress')
    write('frunion.csv',shortest('fresh.csv','fresha.csv','freshb.csv','fr2.csv'))
    write_jobs(['frunion.csv'],'frunion.txt')
    run('./repack','frunion.txt','repacked.csv',18,record='repack.log')
    py('bounded.py','frcool','repacked.csv','--threads',2,'--stage','reheat','--sec',.17,'--seed',614119,record='frcool.log')
    py('bounded.py','warm','base2.csv','--threads',2,'--sec',.135,'--stage','anneal',record='warm.log')
    write_jobs(['warm.csv'],'warm.txt');write_jobs(['frcool.csv'],'frcool.txt')
    run('./splice','warm.txt','frcool.txt','joint.csv',1000,record='joint.log')
    py('bounded.py','warm2','warm.csv','--threads',2,'--stage','reheat','--sec',.45,'--seed',765252,record='warm2.log')
    import csv
    w,d=read('warm.csv'),read('frcool.csv')
    r={x['id']:int(x['products']) for x in csv.DictReader(open('fresh_build.csv'))}
    ids=sorted([k for k in P if len(d[k])>=15 and len(d[k])<=len(w[k])+6 and (r[k] or len(d[k])<=len(w[k])+1)],key=lambda k:(len(d[k])-len(w[k]),-r[k]))
    Path('close.txt').write_text('\n'.join(ids))
    py('bounded.py','frdeep','frcool.csv','--ids','close.txt','--threads',1,'--stage','anneal','--sec',.67,'--seed',77112,record='frdeep.log')
    py('rebuild.py','rootfix','warm2.csv','joint.csv','--threads',2,'--sec',.17,record='rootfix.log')
    py('prioritize.py')
    py('bounded.py','longpass','rootfix.csv','--threads',3,'--sec',1.05,'--seed',853046,'--ids','long.txt','--stage','reheat',record='longpass.log')
    py('bounded.py','midpass','longpass.csv','--threads',3,'--sec',.78,'--seed',269059,'--ids','medium.txt','--stage','anneal',record='midpass.log')
    late()
def late():
    py('campaign.py','--prefix','refine','--input','frdeep.csv','--threads',3,'--passes','reheat=0.73','--seed',830601,'--ids','close.txt',record='refine.log')
    write_jobs(['refine1.csv'],'donor.txt')
    write_jobs(['midpass.csv'],'incumbent.txt')
    run('./splice','incumbent.txt','donor.txt','latejoint.csv',1000,record='latejoint.log')
    py('continue_search.py',record='continue.log')
def verify():
    py('test_local.py')
    py('oracle.py')
    py('certify.py','--warm','warm.csv','warm2.csv','joint.csv','rootfix.csv','longpass.csv','midpass.csv','latejoint.csv','focus.csv',
       '--fresh','frfocus.csv',record='certify.log')
    for f in ('submission_latent_bilinear_cleanroom','from_scratch_latent'):
        def arg(p):
            if os.name=='nt':return str(p)
            return subprocess.check_output(['wslpath','-w',str(p)],text=True).strip()
        run(base/'target/release/elf-calc.exe','verify','--input',arg(inputs),'--submission',arg(here/(f+'.csv')),record=f+'.verify.log')
        print(Path(f+'.verify.log').read_text())
    py('check.py')
    py('report.py')
if __name__=='__main__':
    action=sys.argv[1] if len(sys.argv)>1 else 'audit'
    if action=='search':search()
    elif action=='late':late()
    elif action!='audit':raise SystemExit('Choose search or audit')
    verify()



