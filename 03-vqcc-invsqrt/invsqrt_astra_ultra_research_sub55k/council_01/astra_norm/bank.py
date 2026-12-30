# SPDX-License-Identifier: Apache-2.0
from limited import *
def verify(net):
    assert len(net)==17
    for k in range(10):
        w=list(range(11-k))+[-1]*k
        for a,b,v in net:
            if v>>k &1:w[a],w[b]=w[b],w[a]
        assert w==[-1]*k+list(range(11-k))
def mirror(net):
    return [(10-b,10-a,v) for a,b,v in reversed(net)]
def norm(net):
    return tuple(min(a,b)*16+max(a,b) for a,b,v in net)
if __name__=='__main__':
    frozen()
    bank=set();sources={}
    def add(net):
        verify(net)
        word=min(norm(net),norm(mirror(net)))
        bank.add(word)
    for n in ('nets','reverse','novel','novel_mirror'):
        file=BANK/(n+'.txt');rows=0
        for line in open(file):
            net=[(w>>14,(w>>10)&15,w&1023) for w in map(int,line.split())]
            add(net);rows+=1
        sources[n]=dict(rows=rows,sha256=digest(file))
    from cut import routes
    for net in routes():add(net)
    use(KEY)
    from core import norm_root
    add([(a,b,sum((sum(j<=k for j in terms)&1)<<k for k in range(10))) for _,a,b,terms in norm_root.NET11])
    with open('bank.dat','w',encoding='ascii') as f:
        for net in sorted(bank):print(*net,file=f)
    print(len(bank))
    save('bank.json',dict(imported=sources,additional=3,unique=len(bank),data_sha256=digest('bank.dat')))
