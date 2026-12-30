# SPDX-License-Identifier: Apache-2.0
from local5 import *
def verify_prior():
    path=OLD4/'RESEARCH.sha256'
    assert digest(path)=='aac2e80ca4c524590ea57880dccc282252e45c907fa370cfacef39fc912ce3bd'
    for i,line in enumerate(path.read_text().splitlines(),1):
        h,rel=line.split(maxsplit=1);f=(OLD4/rel).resolve(strict=True)
        assert f.is_relative_to(OLD4) and f.suffix not in ('.kmx','.kmb') and digest(f)==h
    assert i==82
    assert sha(live(18))==rec4('live')['VERIFIED']['data']['18']['sha']
    assert sha(fixture(18))==rec4('fixtures')['VERIFIED']['site_hashes']['18']
def main():
    verify_prior()
    if '--hash-only' in sys.argv:
        assert sha(bank())==rec5('route')['VERIFIED']['hash']
        print('VERIFIED previous manifest and route');return
    ar=np.zeros((103078,61),np.uint16)
    for pos,z in pieces(live(18),4096):
        ix=np.flatnonzero(fixture(18)[pos:pos+z.shape[1],0])
        if not len(ix):continue
        d,q,e=ag.decode(z[:,ix],18)
        origin=d.copy();E=e.copy()
        for k in range(19,36):
            sel=e[0]!=0
            ix=ix[sel]
            if not len(ix):break
            origin,E=origin[:,sel],E[:,sel]
            d,q,e=ag.forward(d[:,sel],q[:,sel],e[:,sel],1)
            f=ratio(d,q);j=2*(k-19)+1
            ar[pos+ix,0]=k;ar[pos+ix,j:j+2]=f.T
            if k in CUTS:
                h=2*(k-18);n=WIDTH[k];t=35+h-8
                ar[pos+ix,t:t+n]=e[:n].T
                eq(ag.solve(prod(d,E[:h+n])[h:h+n],origin,n),e[:n])
    assert (ar[ar[:,0]>0,0]>=21).all()
    counts={tag:{k:pop(ar[sl,0]>=k) for k in range(21,36)} for tag,sl in COHORTS.items()}
    for tag in ('weighted','historical','directed'):
        assert counts[tag][35]==rec4('nine')['VERIFIED']['real_cohorts'][tag]
        assert counts[tag][21]==rec4('fixtures')['VERIFIED']['cohorts'][tag]['hits']['18']
    p=HERE5/'tmp'/'route.npy'
    if p.exists():eq(ar,bank())
    else:np.save(p,ar,allow_pickle=False)
    print('VERIFIED',counts,flush=True)
    done5('route',dict(rows=len(ar),hash=sha(ar),counts=counts,scope='Only consecutive unit advances starting at m=18 after three valid unit steps.'),dict(build=False,net_saving=None))
if __name__=='__main__':main()
