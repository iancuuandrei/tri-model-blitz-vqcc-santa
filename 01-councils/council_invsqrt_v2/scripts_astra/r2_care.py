"""Actual Lane 1 stage words, K patches and Neon/Fable cross-controls."""
from r2_env import *
sys.path.insert(0,str(LS))
import core as C, folded,router,angles
from exception import adjust_pre_div2,offset
from numeric import main as mainword
def phaseword(x,k,n):
    sf=np.array([math.isqrt(i) for i in n.tolist()],I)
    s=sf+(n-sf*sf>sf);r=n-s*s
    # Fable 15-bit linear coefficient, 7-bit square and 6-bit scale
    # address, 5-bit rounded quadratic scale. Use exact integer rounding.
    def rounded(a,b):return (a+b//2)//b
    lead=rounded(1<<40,s)<<24
    den=s*s*s
    e=np.where(den<=1<<30,32,np.where(den<=1<<31,31,np.where(den<=1<<32,30,29)))
    # c1=2^62/s^3
    shift=e-14
    c1=rounded(np.left_shift(1,62-shift),den)<<shift
    a=np.abs(r)>>4
    sq=(a*a+a)<<8
    sm=1024+np.minimum(s-1024,1023)//16*16+8
    gd=sm**5
    # g=3*2^61/sm^5. Exact floor-log2 via a tiny table.
    lg=np.array([((3<<61)//int(d)).bit_length()-1 for d in np.unique(gd)],I)
    gs=lg[np.searchsorted(np.unique(gd),gd)]-4
    cv=rounded(np.left_shift(3,61-gs),gd)<<gs
    v=lead-2*r*c1+sq*cv
    return [(((v+(1<<(b-1)))>>b)<<(b+k)) for b in (28,29)]
def main():
    cover=np.zeros(1<<19,bool);cfg=angles.fit()
    labels={};phys=defaultdict(list);counts=Counter();groups=defaultdict(list)
    extra=[]
    for x in chunks():
        n,k=norm(x);ref=reference(x)
        kr,q,p,D,_=adjust_pre_div2(x);d=q*2+1
        u=2*p+folded.correction()[(p>>7)+2048];y,r=mainword(q,u)
        cover[p&524287]=True
        assert np.all(((u^p)>=0)&(u>=-524288)&(u<524288))
        t=router.observable(y,kr)
        bias=offset(x)<<61
        th=(t<<28)+bias
        check(labels,'Lane_unfitted33',x,th,ref)
        exact=th.copy()
        for i,v in enumerate(cfg['delta']):exact+=((t>>i)&1)*v
        check(labels,'Lane_33',x,exact,ref)
        check(labels,'Lane_32_frozen_drop_LSB',x,exact-(t&1)*cfg['angles'][0],ref)
        check(labels,'Lane_32_round_word',x,(((y+1)>>1)<<(29+kr))+bias,ref)
        check(labels,'Lane_32_nearest_absolute',x,((exact+(1<<28))>>29)<<29,ref)
        a,b=phaseword(x,k,n)
        check(labels,'M3_36',x,a,ref);check(labels,'M3_35',x,b,ref)
        # One representative per unique normalized n. k<=7 all use
        # identical P. k>=8 exceptions are only the first 63 x.
        u0=(k==0)|((k==1)&(n>N))
        for val in np.unique(d[u0]):
            mask=u0&(d==val)
            phys[int(val)].append(p[mask].astype(np.int32))
        for i in np.flatnonzero(x<=63):extra.append((int(d[i]),int(p[i])))
    assert labels['Lane_33']['margin']==71998893
    assert [labels[t]['margin'] for t in ('M3_36','M3_35')]==[402122068,256136269]
    buf=HERE/'r2_P.bin'
    buf.write_bytes(np.packbits(cover,bitorder='little').tobytes())
    for name in ('Lane_33','M3_36','M3_35'):
        labels[name]['charge']=price(labels[name]['margin'],32 if name=='M3_35' else 33,2 if name=='Lane_33' else 1)
    def analyze(vec,tag):
        mins=defaultdict(lambda:1<<40);pairs=Counter();num=0
        for d,groups0 in sorted(vec.items()):
            ps=np.sort(np.concatenate(groups0).astype(I));num+=len(ps)
            u=2*ps+folded.correction()[(ps>>7)+2048]
            for key,vals in [('P',ps),('U',u),('Uhalf',u>>1),('9U16',9*u>>4),('27U32',27*u>>5)]:
                dif=np.diff(np.sort(vals))
                pairs[key]+=int((dif==0).sum());mins[key]=min(mins[key],int(dif.min()))
        return dict(n=num,smallest=dict(mins),collisions=pairs)
    canon=analyze(phys,'canonical')
    assert canon['n']==2350089
    for d,p in extra:phys[d].append(np.array([p],np.int32))
    enriched=analyze(phys,'all')
    neon={}
    for m in (4,5,6,7):
        smallest=10**9;nn=0;c=Counter()
        for v in range(1<<m,2<<m):
            a=(2*v+1)<<(9-m);w=1<<(9-m)
            z=np.arange((a-w)**2,(a+w)**2,dtype=I)
            z=z[(z<=N)|((z&3)==0)];nn+=len(z)
            p=(((z-a*a)<<24)+(a*a//2))//(a*a)
            # u = nearest(2^27*(a/sqrt(n)-1)) via integer square root
            u=np.array([((math.isqrt((a*a<<56)//int(x))+1)>>1)-(1<<27) for x in z.tolist()],I)
            smallest=min(smallest,int(np.diff(p).min()))
            for key,t in [('P',p),('U',u),('half',u>>1),('9U16',u*9>>4),('27U32',u*27>>5)]:
                c[key]+=int(np.count_nonzero(np.diff(t)==0))
        neon[m]=dict(n=nn,minP=smallest,collisions=c)
    out=dict(phase=labels,cr7_normal=canon,cr7_plus_patches=enriched,neon_ideal=neon,reachable=int(cover.sum()),
             forbidden=[int(i) for i in (253056,253057,253184,260735,260863,260991,261119) if cover[i]])
    print(out)
    assert not out['forbidden']
    report('care',out,[buf,LS/'vendor/imodel.py',LS/'exception.py',LS/'numeric.py',LS/'angles.py',LS/'router.py',
                       PEER/'scripts_neon/m8_exp1_tripled_root_reprice.py',PEER/'scripts_fable/m3a2_quadratic_and_finalists.py'])
if __name__=='__main__':main()
