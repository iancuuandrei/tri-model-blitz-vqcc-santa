"""Consecutive tensor test after all eight replacements, three merges and 27 caches."""
from release import *
import bisect
def run():
    T=vector('I')
    t=0
    for buf in released():
        T.extend(t+i for i,v in enumerate(buf) if v>>30!=3)
        t+=len(buf)
    assert len(T)==327469
    ledger={}
    for _,(end,i,n,st,l,r) in sorted(algebra.spans().items()):
        if any(tag=='jet' and b>l and a<r for a,(b,rep,tag) in changes.items()):continue
        L,R=remap(l),remap(r)
        u,v=bisect.bisect_left(T,L),bisect.bisect_left(T,R)
        assert v-u in (n-1,n)
        ledger[u]=(v,i,v-u,st,L,R)
    for k,j in enumerate(json.loads((OUT/'rebindings.json').read_text())['jets']):
        L,R=remap(j['begin']),remap(j['end'])
        u,v=bisect.bisect_left(T,L),bisect.bisect_left(T,R)
        assert v-u==j['after']
        a=42 if k==0 else 99
        for h in range(3):
            s=u+a*h
            ledger[s]=(s+a,3000000+k*3+h,a,'terminal' if k==0 else 'converter',
                       L if h==0 else T[s],R if h==2 else T[s+a])
    print('post census',Counter(row[2] for row in ledger.values()),len(ledger))
    assert len(ledger)==3875
    with (D/'blocks.tsv').open('w',newline='') as f:
        writer=csv.writer(f,delimiter='\t')
        writer.writerow('T_0 T_1 id rank stage l r'.split())
        for s,key in sorted(ledger.items()):writer.writerow((s,*key))
    certify.spans=lambda:ledger
    certify.chunks=released
    certify.OUT=common.OUT=D
    certify.adjacent()
if __name__=='__main__':run()
