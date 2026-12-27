"""Only persist a strictly shorter submission after independent replay and official verification."""
from portfolio import *

def parse_result(f):
    with f.open(encoding='ascii') as fh:
        line=fh.readline().split()
        if len(line)!=4 or line[0]!='R':
            raise ValueError(f'not an R block {f}')
        _,pid,old,new=line
        out=[]
        for _ in range(int(new)):
            op,a,b,c=fh.readline().split()
            out.append([op,int(a),int(b),int(c)])
        assert not fh.read().strip()
        return pid,int(old),out

def order(stat):
    return stat['ops'],stat['peak_write'],stat['writes48'],stat['steps48']

def main():
    if not __debug__: raise RuntimeError('Python -O disables validation')
    P,B=read()
    assert sha(pfile)=='b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428'
    selected=dict(B)
    sources={}
    base={k:replay(P[k],B[k]) for k in P}
    chosen=dict(base)
    for f in sorted([*here.glob('*.win'),*here.glob('*.schedule')]):
        pid,old,out=parse_result(f)
        assert old==len(B[pid])
        assert (len(out)<old if f.suffix=='.win' else len(out)==old)
        stats=replay(P[pid],out)
        if order(stats)<order(chosen[pid]):
            selected[pid]=out
            chosen[pid]=stats
            sources[pid]=f.name
    score=0; improvements=[];audit=[]
    for pid,prog in selected.items():
        stats=replay(P[pid],prog)
        score+=len(prog)
        if len(prog)<len(B[pid]):
            improvements.append(dict(id=pid,old=len(B[pid]),new=len(prog),saved=len(B[pid])-len(prog),
                                source=sources[pid],peak=stats['peak_write'],divisions=stats['divisions']))
        audit.append(dict(id=pid,source=sources.get(pid,'zikuanqi-santa baseline'),old=len(B[pid]),new=len(prog),
             peak_before=base[pid]['peak_write'],peak_after=stats['peak_write'],
             wall_before=base[pid]['writes48'],wall_after=stats['writes48'],
             live_before=base[pid]['steps48'],live_after=stats['steps48']))
    print('independent replay',len(selected),'puzzles',score,'ops',len(improvements),'shorter',len(sources)-len(improvements),'repacked')
    print('write slots at 48:',sum(r['wall_before'] for r in audit),'->',sum(r['wall_after'] for r in audit))
    if score>=123788:
        print('No improvement verified. Keeping the original and any prior output untouched.')
        return 2
    stage=here/'candidate.tmp.csv'
    savecsv(stage,[dict(id=k,program=json.dumps(v,separators=(',',':'))) for k,v in selected.items()])
    assert [(r['id'],json.loads(r['program'])) for r in rows(stage)]==list(selected.items())
    exe=proj/'target/release/elf-calc.exe'
    env=dict(os.environ,RAYON_NUM_THREADS='1')
    def verify(path):
        cmd=[str(exe),'verify','--input',str(pfile),'--submission',str(path)]
        result=subprocess.run(cmd,cwd=here,encoding='utf8',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env)
        print(result.stdout.strip())
        assert result.returncode==0
        assert f'VERIFIED puzzles=1000 score={score} ' in result.stdout
        assert 'submission_sha256='+sha(path) in result.stdout
        return result.stdout
    verify(stage)
    if dest.exists():
        prev=list(rows(dest))
        if sum(len(json.loads(r['program'])) for r in prev)<score:
            raise RuntimeError('Refusing to overwrite better existing submission')
    stage.replace(dest)
    log=verify(dest)
    (here/'verification.txt').write_text(log,encoding='utf8')
    savecsv(here/'improvements.csv',improvements)
    savecsv(here/'allocation_audit.csv',audit)
    assert sha(bfile)==base_sha
    return 0
if __name__=='__main__': sys.exit(main())