"""Repack only the remaining baseline-length rows with saturated registers."""
from portfolio import *
if __name__=='__main__':
    P,B=read()
    A={r['id']:json.loads(r['program']) for r in rows(dest)}
    assert len(A)==1000 and P.keys()==A.keys()
    pick=[]
    for pid in A:
        m=replay(P[pid],A[pid])
        if m['peak_write']==48 and len(B[pid])==m['ops'] and not m['duplicate_writes']:
            pick.append((m['writes48'],pid))
    pick.sort(reverse=True)
    (here/'hard.pfmt').write_text(''.join(block(k,P[k],A[k]) for _,k in pick),encoding='ascii',newline='\n')
    print(len(pick),'remaining non-duplicate baseline-length rows',sum(x for x,k in pick),'at-limit writes')