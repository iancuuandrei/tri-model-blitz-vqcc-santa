"""Independently verify and label alternate programs from the local yeshenyue snapshot."""
from portfolio import *
other=src.parent/'yeshenyue-santa/data/best_verified.csv'
expected='4aff10af9abe1d5c46ca966996ae4d697d29c1fa1d8b62c2eb039fa5b9b18bfe'
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Do not use python -O')
    P,B=read()
    assert sha(other)==expected
    result=subprocess.run([str(proj/'target/release/elf-calc.exe'),'verify','--input',str(pfile),'--submission',str(other)],
        cwd=here,encoding='utf8',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=dict(os.environ,RAYON_NUM_THREADS='1'))
    assert result.returncode==0 and 'VERIFIED puzzles=1000 score=123790 ' in result.stdout
    assert 'submission_sha256='+expected in result.stdout
    (here/'yeshenyue_verify.txt').write_text(result.stdout,encoding='utf8')
    D={r['id']:json.loads(r['program']) for r in rows(other)}
    assert len(D)==1000 and P.keys()==D.keys()
    pick=[];variants=[];summary=[]
    for pid,b in B.items():
        d=D[pid]
        metrics=replay(P[pid],d)
        if b!=d and len(d)<=len(b):
            variants.append(block(pid,P[pid],d))
        if len(d)<len(b):
            pick.append(block(pid,P[pid],d))
            name='seed_yeshenyue_'+pid+'.win'
            (here/name).write_text('R '+pid+' '+str(len(b))+' '+str(len(d))+'\n'+''.join(' '.join(map(str,j))+'\n' for j in d),encoding='ascii')
            summary.append(dict(id=pid,old=len(b),new=len(d),saved=len(b)-len(d),seed=other.name,
                 seed_sha256=expected,peak_live=metrics['peak_live'],steps48=metrics['steps48'],peak_write=metrics['peak_write']))
    savecsv(here/'alternate_seeds.csv',summary)
    (here/'alternate7.pfmt').write_text(''.join(pick),encoding='ascii',newline='\n')
    (here/'alternate_all.pfmt').write_text(''.join(variants),encoding='ascii',newline='\n')
    print(result.stdout.strip())
    print(len(pick),'shorter entries;',sum(r['saved'] for r in summary),'saved;',len(variants),'shorter or equal alternative rows')