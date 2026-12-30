# SPDX-License-Identifier: Apache-2.0
from local4 import *
def verify_prior():
    path=OLD3/'RESEARCH.sha256'
    assert digest(path)=='6cac400c85f63efd683e018026ad833002bce2d676fa199c91eefce2ced8a5f1'
    n=0
    for line in path.read_text().splitlines():
        h,rel=line.split(maxsplit=1);f=(OLD3/rel).resolve(strict=True)
        assert f.is_relative_to(OLD3) and f.suffix not in ('.kmx','.kmb') and digest(f)==h
        n+=1
    assert n==86
def collect(src,out,base):
    refs=rec3('direct3')['VERIFIED']['cohorts']
    hashes=Hs('18','28')
    hits={18:0,28:0}
    for pos,s in pieces(src,4096):
        w=blank(71,s.shape[1]);lev=np.zeros(s.shape[1],np.int32)
        for ids,_,d,_,q,e in packets(s):
            w[:,ids]=ag.encode(d,q,e);lev[ids]=len(q)
        for m in out:
            # Occupied off-branch data. The reference leaves T intact.
            frame=out[m][base+pos:base+pos+s.shape[1]]
            frame[:,1:]=s[:39].T
            frame[:,17:19]=frame[:,15:17]
            frame[:,19:]=0
        for m in range(32):
            ix=np.flatnonzero(lev==m)
            if not len(ix):continue
            d,q,e=ag.decode(w[:,ix],m)
            if m in hits:
                idx=np.arange(len(ix));a,b,y=d,q,e[:8];polys=[];jets=[]
                for j in range(3):
                    live=y[0]!=0
                    idx=idx[live]
                    if not len(idx):break
                    polys=[v[:,live] for v in polys];jets=[v[:,live] for v in jets]
                    old=a[:,live]
                    a,b,y=ag.forward(old,b[:,live],y[:,live],1)
                    jets.append(a[:4]);polys.append(ratio(a,old))
                if len(idx):
                    eta,divisor=direct(a,b,m==18);eq(divisor,d[:2,idx])
                    inp=e[6:8,idx];eq(transition(inp,a,divisor,eta,False),y)
                    f1,f2,f3=polys
                    u=prod(f3,f2);u[2]^=1
                    h=e[:6,idx]
                    eq(ag.solve(cut(u,6),a,6),h)
                    frame=np.vstack((homogeneous(len(idx)),a[:8],b[:6],inp,y,divisor,h,u,f2,f3,jets[0],f1))
                    assert frame.shape==(40,len(idx))
                    out[m][base+pos+ix[idx]]=frame.T
                    hits[m]+=len(idx)
                    hashes[str(m)].update(canonical_bytes(np.vstack((eta,divisor,y))))
            if m==31:break
            for t,sel in groups(first(e)):
                if t>=35-m:continue
                h=t+1;J=ix[sel]
                w[:,J]=ag.encode(*ag.forward(d[:,sel],q[:,sel],e[:,sel],h));lev[J]+=h
    label={0:'weighted',102400:'historical',102414:'directed'}[base]
    assert hexes(hashes)==refs[label]['digests']
    for m in hits:assert hits[m]==refs[label]['stats'][str(m)]['active']
    print('VERIFIED',label,hits,flush=True)
    return dict(rows=len(src),hits=hits,digests=hexes(hashes))
def main():
    verify_prior()
    if '--hash-only' in sys.argv:
        r=rec4('fixtures')['VERIFIED']
        for m in (18,28):assert sha(fixture(m))==r['site_hashes'][str(m)]
        print('VERIFIED parent manifest and input arrays',flush=True)
        return
    src=source()
    out={m:np.zeros((103078,40),np.uint16) for m in (18,28)}
    stats={}
    for cohort,x,base in [('directed',extras(),102414),('historical',src[102400:],102400),('weighted',src[:102400],0)]:
        stats[cohort]=collect(x,out,base)
    for m,a in out.items():
        dest=HERE4/'tmp'/('site'+str(m)+'.npy')
        if dest.exists():eq(a,fixture(m))
        else:np.save(dest,a,allow_pickle=False)
    done4('fixtures',dict(source=sha(src),cohorts=stats,site_hashes={m:sha(a) for m,a in out.items()}),dict(net_saving=None,build=False))
if __name__=='__main__':main()
