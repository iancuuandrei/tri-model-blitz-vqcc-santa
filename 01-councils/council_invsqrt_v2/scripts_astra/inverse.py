"""M7: exact unnormalized inversion, physical CR7 word, and fixed point XAG."""
from xag import *
sys.path.insert(0,str(SRC))
from core import ROOT as CRROOT
from exception import adjust_pre_div2,offset
from numeric import main as mainword, M
from folded import correction
from collections import Counter
def cr(x):
    k,q,P,D,_=adjust_pre_div2(x)
    d=q*2+1
    u=2*P+correction()[(P>>7)+2048]
    y,v=mainword(q,u)
    return k,d,P,D,u,y,v
def poly(d,y,L,prec):
    a=16*d*d
    t=d*y-(1<<34)
    # symmetric step except exact half values, which round toward +infinity
    z=(-1)**L*(L+1)*a
    for j in reversed(range(L)):
        f=prec[j]; step=34-f
        w=(t+(1<<step)//2)>>step
        z=(-1)**j*(j+1)*a+((w*z+(1<<(f-1)))>>f)
    return z
def graph(L,prec):
    g=Graph(34)
    d=[1]+g.ins[:7]+[1]
    y=g.ins[7:]
    a=[0]*4+g.mul(d,d,18,square=True)
    hh=[ext(a,26)]
    for j in range(1,L+1):
        hh.append(g.add(hh[-1],ext(a,26)))
    for j in range(1,L+1,2):hh[j]=g.add([t^1 for t in hh[j]],const(1,26))
    z=hh[-1]
    for j in reversed(range(L)):
        f=prec[j];step=34-f
        t=g.mul(d,y,28,bias=(1<<step)//2)[step:]
        v=g.mul(t,z,26+f,True,True,1<<(f-1))[f:]
        z=g.add(hh[j],v)
    return g,z[:22]
def inv(M,ys):
    return np.array([(((1<<(M+1))//(a*a))+1)>>1 for a in ys.tolist()],I)
def analyze():
    H,phase,by={}, {}, Counter()
    last=1<<40
    variants=[(2,[f,f]) for f in range(23,35)]+[(3,[f,f,f]) for f in range(23,35)]
    variants+=[(3,[f,20,13]) for f in (25,26,27,28,30,34)]+[(3,[f,19,12]) for f in (25,26,27,28,30,34)]
    variants+=[(2,[f,20]) for f in (25,26,27,28,30,34)]
    y_low=1<<40;y_high=0
    for x in chunks():
        target=reference(x)
        n,k=norm(x)
        # floor(2^34/sqrt(x)), nearest, and exact normalized Y.
        w2=np.array([math.isqrt((1<<70)//v) for v in x.tolist()],I)
        w=w2>>1; wnear=(w2+1)>>1
        assert last>w[0] and np.all(w[1:]<w[:-1]);last=w[-1]
        for tag,wrd,s0,B in [('floor',w,0,68),('mid',w*2+1,1,70),('nearest',wnear,0,68)]:
            check(phase,tag,x,wrd<<(30-s0),target)
            table(H,'W34x_'+tag,inv(B,wrd)!=x,x)
        k0,d,P,D,u,y,v=cr(x)
        y_low=min(y_low,int(y.min())); y_high=max(y_high,int(y.max()))
        check(phase,'raw_CR7_plus_offsets',x,((y<<k0)<<28)+(offset(x)<<61),target)
        yideal=np.array([(math.isqrt((1<<74)//v)+1)>>1 for v in n.tolist()],I)
        check(phase,'ideal36',x,(yideal<<k)<<28,target)
        table(H,'literal52_Y16',inv(52,(yideal+512)>>10)!=n,x)
        table(H,'correct72_ideal',inv(72,yideal)!=n,x)
        table(H,'correct72_CR7',inv(72,y)!=n,x)
        table(H,'correct72_CR7_x5plus',(inv(72,y)!=n)&(x>4),x)
        dclean=np.array([2*(math.isqrt(a)>>3)+1 for a in n.tolist()],I)
        table(H,'deg2ideal',poly(dclean,yideal,2,[34,34])!=n,x)
        table(H,'deg3ideal',poly(dclean,yideal,3,[34]*3)!=n,x)
        # suppress only the four explicitly patched inputs, billed separately
        assert np.all(d[x>=5]==dclean[x>=5])
        hh=np.abs(d*y-(1<<34))
        by['max_abs_A']=max(by['max_abs_A'],int(hh.max()))
        for L,prec in variants:
            z=poly(d,y,L,prec)
            table(H,str(prec),z!=n,x)
            table(H,str(prec)+'_std',(z!=n)&(x>4),x)
        # Montgomery hypothesis on actual tapered words, fwd stage residues
        q=d>>1
        sig,r=M.div2(q,D)
        table(H,'CR7_div2_residual_lowbit',((r+d*P)&1)!=0,x)
        table(H,'CR7_div2_residual_mod4',((r+d*P)&3)!=0,x)
        table(H,'CR7_main_residual_mod8',((v+d*y)&7)!=0,x)
        table(H,'CR7_div2_natural_full',((D<<9)-P*d)%(1<<9)!=(r&511),x)
        by['residues_div2']|=sum(1<<(int(a)&3) for a in np.unique(r))
        by['residues_main']|=sum(1<<(int(a)&7) for a in np.unique(v))
        # P alone cannot stand for (d,P); count exact missing d by pigeonhole.
        if x[0]==1:
            sample=[(int(a),int(b),int(c),int(e)) for a,b,c,e in zip(x[:5],n[:5],d[:5],y[:5])]
        for j in range(4):
            if j<len(x) and x[j]<=4:by['special_'+str(x[j])]=int(poly(d[j:j+1],y[j:j+1],3,[34]*3)[0])
    for name in ('nearest','mid','floor','ideal36'):
        R={'nearest':31,'mid':32,'floor':31,'ideal36':33}[name]
        phase[name].update(charge=price(phase[name]['margin'],R,1))
    print('geometry',phase,sample,by,flush=True)
    print({k:v['failures'] for k,v in H.items() if not k.startswith('[') or k.endswith('_std')},flush=True)
    costs={}
    assert by['max_abs_A']+(1<<11)<1<<27
    for L,prec in variants:
        if H[str(prec)+'_std']['failures']==0 or prec==[34]*L:
            g,bits=graph(L,prec)
            costs[str(prec)]=g.budget(bits,22+3)
    name=min(costs,key=lambda t:(H[t+'_std']['failures'],costs[t]['CCX']))
    prec=json.loads(name)
    g,bits=graph(len(prec),prec)
    print('selected',name,costs[name],flush=True)
    for x in chunks(65536):
        k,d,P,D,u,y,v=cr(x)
        z=poly(d,y,len(prec),prec)
        replay(g,[(d>>1,7),(y,27)],bits,z)
    return dict(inversions=H,phase=phase,ranges=by,Y_range=[y_low,y_high],sample=sample,selected=name,gate_model=costs,replayed=N,unpaid_signs=0)
if __name__=='__main__':
    data=analyze()
    dump('inverse',data,[HERE/'xag.py']+[SRC/e for e in ('numeric.py','exception.py','hsearch.py','vendor/norm_root.py','vendor/imodel.py')])
