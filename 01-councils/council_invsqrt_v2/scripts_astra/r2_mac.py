"""M3 x M10: real sign-row MAC with a clean carry-out and its exact
cheaper adjoint. HMR coefficient check on all legal operand instances."""
from r2_env import *
import kickmix as km
sys.path.insert(0,str(LS))
from core import K,A,Tape
def circuit(m,n):
    count=2*(m+n)
    q=count+m-1
    c=Tape(q);c.alloc(count-22);c.tag('MAC')
    a=list(range(m));b=list(range(m,m+n));t=list(range(m+n,count))
    def frame(j):
        c.x(b[j])
        for z in a:c.cx(b[j],z)
        c.x(b[j])
    for j in range(n):
        frame(j)
        if j==0:
            for x,y in zip(a,t):c.cx(x,y)
        else:
            win=t[j:j+m];carry=[(None,None)]
            for i in range(m-1):carry.append(A._maj_compute(c,a[i],win[i],carry[i][0]))
            z=carry[-1][0];u=a[-1];v=win[-1];out=t[j+m]
            # Highest output is clean and its adjoint is an HMR + CZ.
            c.cx(z,u);c.cx(z,v);c.and_compute(u,v,out)
            c.cx(z,v);c.cx(z,u);c.cx(z,out)
            for i in reversed(range(m)):
                A._sum_into(c,a[i],carry[i][0],win[i])
                if i:A._maj_erase(c,a[i-1],win[i-1],carry[i-1][0],*carry[i])
        frame(j)
    fw=K.kmx_text(c,list(range(22))).splitlines()[23:]
    c.ops+=c.rev(c.ops)
    lines=K.kmx_text(c,list(range(22))).splitlines()[23:]
    f=km.Circuit('\n'.join(fw));r=km.Circuit('\n'.join(lines[len(fw):]))
    return list(map(parse,lines)),len(fw),dict(m=m,n=n,kernelQ=c.peak,forward=f.operation_statistics().num_toffoli_like,
       reverse=r.operation_statistics().num_toffoli_like,HMR=sum(s.startswith('HMR') for s in lines),
       active_with_11_root_4_scale=c.peak+15)
def main():
    out={}
    for width in (13,15):
        op,cut,data=circuit(12,width)
        assert data['forward']==12*(width-1) and data['reverse']==11*(width-1)
        exps=set();n=0;bad=0
        for x in chunks(65536):
            v,k=norm(x)
            h=np.array([math.isqrt(i) for i in v.tolist()],I);s=h+(v-h*h>h)
            r=v-s*s;u=r+2048
            den=s*s*s;e=np.where(den<=1<<30,32,np.where(den<=1<<31,31,np.where(den<=1<<32,30,29)))
            shift=e-(width-1)
            B=(np.left_shift(1,62-shift)+(den>>1))//den
            assert np.all((u>=0)&(u<4096)) and np.all(B<(1<<width))
            exps.update(map(int,np.unique(shift+k)))
            w=words(u,12)+words(B,width)+[0]*(data['kernelQ']-12-width)
            base=w[:];debt={};one=(1<<len(x))-1
            for i,(g,d,b) in enumerate(op):
                if i==cut:
                    a=bits_to_w(w[12+width:24+2*width],len(x));f=(1<<width)-1
                    assert np.array_equal(a+u*f+4095*B-4095*f,2*u*B)
                    assert np.array_equal(-a-u*f+B+4095*f,-2*r*B)
                    assert w[:12+width]==base[:12+width] and not any(w[24+2*width:])
                if g=='HMR':debt[d[1]]=w[d[0]];w[d[0]]=0
                elif b is not None:debt[b]^=ph(g,d,w,one)
                else:opdata(g,d,w,one)
            assert w==base and not any(debt.values())
            n+=len(x)
        data.update(x=n,residuals=0,shift_values=sorted(exps),round_trip=data['forward']+data['reverse'])
        out[width]=data
        print(data,flush=True)
    # Fable A is a sequence of divisions, no 12x13 MAC inside the estimate.
    d=13*11*2.05+12
    a=94.25+130+2*d+21+60+598.5+147
    out['A']=dict(raw=a,Q=38,charge=228,score=38*(a+228),
        freeHO=38*(a-60+228),freeHO_mincharge=38*(a-60+196.49146372),
        replace_two_divisions_free_slope_and_folds=38*(a-2*d+out[15]['round_trip']+219.23443066))
    # New separate-kick path. Even supply the exact reciprocal to the
    # fused odd divider and *all* coefficients for free. Do not mix the
    # rounded-root and odd-root accuracy assumptions in a positive claim.
    out['new']=dict(macwidth_only=out[15]['kernelQ'],min_score_with_separate_mac=out[15]['active_with_11_root_4_scale']*
          (130+94.25+out[15]['round_trip']+219.23443066),
          stream36_k11_ticks_only=36*(4*11-4),
          stream_score_Q36_even_without_MAC=36*(36*40+130+94.25+219.23443066))
    print(out['A'],out['new'])
    report('mac',out,[LS/'vendor/invsqrt_fc_arith.py',PEER/'scripts_fable/m3c_roundtrip_pricing.py',
        PEER/'scripts_neon/m10_m12_bipolar_csa_walsh_cs.py'])
if __name__=='__main__':main()
