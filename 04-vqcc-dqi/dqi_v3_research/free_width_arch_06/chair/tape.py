# SPDX-License-Identifier: Apache-2.0
from local6 import *
def verify_prior():
    path=OLD5/'RESEARCH.sha256'
    assert digest(path)=='28eb6c58e4f6d8ba1ff3225fc719705500ba359a7413b33294a70c09403be7d7'
    for i,line in enumerate(path.read_text().splitlines(),1):
        h,rel=line.split(maxsplit=1);f=(OLD5/rel).resolve(strict=True)
        assert f.is_relative_to(OLD5) and f.suffix not in ('.kmx','.kmb') and digest(f)==h
    assert i==70
def build(src,label,out):
    old=rec5('project35')['VERIFIED']['cohorts'][label]
    hashes=Hs(*[str(m) for m in SITES]);tally=collections.Counter()
    for pos,s in pieces(src,4096):
        ix=np.arange(s.shape[1]);d=homogeneous(len(ix));q=d[:0];e=s
        for m in range(1,36):
            ok=e[0]!=0
            ix=ix[ok]
            if not len(ix):break
            d,q,e=ag.forward(d[:,ok],q[:,ok],e[:,ok],1)
            f=ag.solve(d,q,2)
            out[pos+ix,70]=m;out[pos+ix,69+2*m:71+2*m]=f.T
            tally[m]+=len(ix)
            if m in SITES:
                x,h,t=head6(s[:,ix],m,d,q);eq(t,e[:4])
                hashes[str(m)].update(canonical_bytes(h))
    assert all(tally[m]==old['hits'][str(m)] for m in SITES)
    assert hexes(hashes)==old['hashes']
    print('VERIFIED',label,len(src),[tally[t] for t in (1,5,7,9,25,33,35)],flush=True)
    return dict(rows=len(src),hits={k:tally[k] for k in range(1,36)},hashes=hexes(hashes))
def main():
    verify_prior()
    if '--hash-only' in sys.argv:
        assert sha(data6())==rec6('tape')['VERIFIED']['hash']
        print('VERIFIED immutable archive and trajectory hashes');return
    s=source();ar=np.zeros((103078,141),np.uint16)
    ar[:102414,:70]=s;ar[102414:,:70]=extras()
    report={}
    for k in ('directed','historical','weighted'):
        sl=COHORTS[k];report[k]=build(ar[sl,:70],k,ar[sl])
    target=HERE6/'tmp'/'tape.npy'
    if target.exists():eq(ar,data6())
    else:np.save(target,ar,allow_pickle=False)
    done6('tape',dict(hash=sha(ar),cohorts=report,scope='Original moments. Level counts the initial consecutive unit steps before a gap or termination. Multipliers are for reference.'),dict(build=False,net_saving=None))
if __name__=='__main__':main()
