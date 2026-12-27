"""Run a second cohort on all 248 live-at-48 inputs, plus the two highest ranked remaining rows."""
from assemble import *
if __name__=='__main__':
    P,B=read()
    prof=list(rows(here/'profile.csv'))
    indices=[r['id'] for r in sorted(prof,key=lambda r:int(r['peak_live'])!=48)][:250]
    records=[];blocks=[]
    for pid in indices:
        base=B[pid];orig=replay(P[pid],base)
        path=here/f'wall_{pid}.schedule'
        seed=base
        if path.exists():
            k,n,alt=parse_result(path)
            assert k==pid and n==len(base)==len(alt)
            if order(replay(P[pid],alt))<order(orig):
                seed=alt
        dst=replay(P[pid],seed)
        records.append(dict(id=pid,old_peak=orig['peak_write'],new_peak=dst['peak_write'],old_wall=orig['writes48'],new_wall=dst['writes48'],repacked=int(seed!=base)))
        blocks.append(block(pid,P[pid],seed))
    savecsv(here/'release_inputs.csv',records)
    (here/'released250.pfmt').write_text(''.join(blocks),encoding='ascii',newline='\n')
    (here/'control250.pfmt').write_text(''.join(block(k,P[k],B[k]) for k in indices),encoding='ascii',newline='\n')
    print(len(indices),'inputs',sum(r['repacked'] for r in records),'rescheduled',sum(r['old_wall'] for r in records),'->',sum(r['new_wall'] for r in records))