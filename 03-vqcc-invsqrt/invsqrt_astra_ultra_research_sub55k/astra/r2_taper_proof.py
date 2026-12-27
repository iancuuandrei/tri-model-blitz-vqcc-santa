"""Integer proof for the rounded non-restoring division architecture.
Use k=1. Each piece lies in one b region where d=D0+s*x, s=8 or 4.
Allow arbitrary positive integer denominators d>=2^21, any integer A,
any real B and any g<=18. No assumptions on low bits of D0.
Require standard unwrapped arithmetic, no signed wrap and no phase branch changes.
"""
from r2_pade import *
M=1<<21
def envelope():
    # cap = sum_j 2^g dist(d/2^j,Z) maximized over d mod 2^g.
    # This is exact over every possible rounding tie with |error|=1/2.
    best=[]
    for g in range(19):
        x=np.arange(1<<g,dtype=I)
        e=np.zeros_like(x)
        for r in range(1,g+1):
            m=x&((1<<r)-1)
            e+=np.minimum(m,(1<<r)-m)<<(g-r)
        best.append(dict(g=g,maximum=int(e.max()),at=int(e.argmax())))
    return best
def coarse(l,r):
    u=1<<(55-23)
    for x in range(l,r+1):
        y,t=refpair(x)
        if (y-t+u-1)//u>(y+t)//u:return x
    raise AssertionError('no F23 obstruction')
def cert(l,r,F,s,E):
    m=(l+r)//2
    mode='grid' if F<30 else 'wide'
    a,b,c=[bounds(x,F,E,mode) for x in (l,m,r)]
    assert a[0]>b[1] and b[0]>c[1]
    # D_r / D_l <= U, so D_l >= s*(r-l)/(U-1).
    U=Fr((r-m)*(a[1]-b[0]),(m-l)*(b[0]-c[1]))
    assert U>1
    lower=Fr(s*(r-l),U-1)
    D=max(M,math.ceil(lower))
    cap=math.ceil(Fr(E*M,D))
    xs=(l,(3*l+r)//4,(l+3*r)//4,r)
    options=[xs] if mode=='wide' else [best_four(xs,F,rad) for rad in (16,48,128)]
    g,vs=max((validate(v,[bounds(x,F,cap,mode) for x in v]),v) for v in options)
    assert l<=vs[0] and vs[-1]<=r and g>0
    return dict(F=F,all_finer=bool(mode=='wide'),x=vs,denominator_lower=D,allowance_times_M=cap,gap=str(g))
def main():
    e=envelope()
    E=max(z['maximum'] for z in e)
    assert E==1601991
    blocks=[]
    for b,s in ((18,8),(19,4)):
        # Adjust the second octave slightly to give its first intervals more room.
        edges=[edge(i,17,b,1)+(min(i,3)*(17-i)*420//14 if b==19 else 0) for i in range(18)]
        edges[-1]-=1
        for l,r in zip(edges,edges[1:]):
            w=[cert(l,r,F,s,E) for F in range(24,31)]
            blocks.append(dict(l=l,r=r,s=s,grid_23_or_coarser_miss=coarse(l,r),cases=w))
    min_gap=min(Fr(row['gap']) for z in blocks for row in z['cases'])
    data=dict(g_le=18,denominator_at_least=M,envelope=e,maximum=E,octaves=2,
              intervals_per_octave=17,segments_at_least=36,least_gap=str(min_gap),least_gap_float=float(min_gap),blocks=blocks)
    print(E,len(blocks),len(blocks)*7,float(min_gap))
    save('r2_taper_proof',data,['common.py','r2_pade.py','r2_taper_proof.py'])
if __name__=='__main__':main()
