"""One position of overlap makes the direct top-word replacement reversible.
No table is counted as a free gate. Upper steps evaluated as functions.
"""
from kernel import *
def controls(w,b):
    return ((w>>(b+1))<<b)|(w&((1<<b)-1))
def layers(p,m=4):
    u=corr(p)&1048575
    old=((p&524287)<<1)&~((1<<m)-1)|(u&((1<<m)-1))
    return old,u

def lift_table(m=4):
    p=np.arange(-262144,262144,dtype=np.int64)
    old,u=layers(p,m)
    assert np.unique(old).size==len(p)
    before=old.copy();conflicts=[];doc=[];tabs=[]
    want=((u>>m)<<(m+1))|(u&((1<<m)-1))
    for b in range(20,m-1,-1):
        a=controls(before,b)
        f=((before^want)>>b)&1
        tbl=np.full(1<<20,2,np.uint8)
        tbl[a]=f
        assert np.array_equal(tbl[a],f)
        tabs.append(tbl)
        before^=f<<b
        assert np.count_nonzero(np.bincount(before))==len(p)
        doc.append(dict(target=b,controls=int((tbl!=2).sum()),toggles=int(f.sum())))
        if b>m:
            mask=(1<<(b-1))-1
            mixed=(old&mask)|(u&~mask)
            conflicts.append(int(len(p)-np.count_nonzero(np.bincount(mixed))))
    assert np.array_equal(before,want)
    for b in range(m,21):
        a=controls(before,b)
        before^=tabs[20-b][a].astype(np.int64)<<b
    assert np.array_equal(before,old)
    return tabs,dict(width=m,inputs=len(p),extra=1,updates=doc,restore_errors=0,forward_errors=0,
                     conflicts_no_overlap=conflicts,conflicts_overlap=0)
def noorder(m=4):
    p=np.arange(-262144,262144,dtype=np.int64)
    old,u=layers(p,m)
    # Explore every possible order of overwriting one position at a time
    # without a spare. Reject at the first non-injective mixed state.
    checked=set();level={0};counts=[];all_live=0
    while level:
        counts.append(len(level));nxt=set()
        for mask in sorted(level):
            for j in range(m,20):
                target=mask|(1<<j)
                if mask==target or target in checked:continue
                checked.add(target)
                y=old^((u^old)&target)
                if np.count_nonzero(np.bincount(y))==len(p):
                    nxt.add(target);all_live|=target
        level=nxt
    return dict(frontier_counts=counts,checked=len(checked),writable=[j for j in range(m,20) if all_live>>j&1])
if __name__=='__main__':
    tabs,out=lift_table()
    out['no_extra_any_order']=noorder()
    save('window.json',out);print(out['no_extra_any_order'],out['conflicts_no_overlap'])
