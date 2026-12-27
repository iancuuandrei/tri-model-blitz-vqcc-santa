"""Independent validator. Uses only Python integer arithmetic, never reference tables."""
from common import save
import math,json
from fractions import Fraction as R
def interval(x):
    r=math.isqrt((1<<130)//x)
    y=(r+1)//2
    t=r>>25
    return y-t,y+t
def preimage(x,f,cap,kind):
    l,r=interval(x)
    u=1<<(55-f)
    # Work in units of output code, translate every preimage by -1/2 for floor.
    if kind:
        lo,hi=R(l,u),R(r,u)
    else:
        lo,hi=(l+u-1)//u,r//u
    assert lo<=hi
    pad=R(1,2)+R(cap,1<<21)
    return lo-pad,hi+pad
def cross(xs,boxes):
    for i in range(3):assert xs[i]<xs[i+1] and boxes[i][0]>boxes[i+1][1]
    a,b,c,d=xs
    e,f,g,h=[boxes[i][i&1] for i in range(4)]
    numerator=(e-f)*(g-h)*(a-c)*(b-d)-(e-g)*(f-h)*(a-b)*(c-d)
    assert numerator>0
    return R(numerator,(e-g)*(f-h)*(a-c)*(b-d))
def chain(xs,lower,upper):
    assert xs[0][0]>=lower and xs[-1][-1]<=upper
    assert all(a[-1]<=b[0] for a,b in zip(xs,xs[1:]))
def check_grid():
    doc=json.load(open('r2_pade.json'))
    results={}
    for p in doc['proofs']:
        rows=p['witnesses']
        chain([w['x'] for w in rows],2**18,2**20-1)
        for w in rows:
            vals=[preimage(x,p['F'],0,p['mode']=='wide') for x in w['x']]
            assert cross(w['x'],vals)==R(w['gap'])
        results[p['F']]=len(rows)+1
    x=doc['coarse']['x']
    a,b=interval(x)
    assert (a+(1<<32)-1)>>32>b>>32
    return results
def check_taper():
    d=json.load(open('r2_taper_proof.json'))
    # For smaller g each error sum is at most the g=18 sum on the same d.
    # Enumerate d once and compare with the separately computed envelope.
    peak=0
    for residue in range(1<<18):
        errors=0
        for bit in range(18):
            r=residue%(2<<bit)
            errors+=abs(((r+(1<<bit))//(2<<bit))*(2<<bit)-r)<<(17-bit)
        peak=max(peak,errors)
    assert peak==d['maximum']
    counts=[];shortest=None
    for base,slope in [(18,8),(19,4)]:
        part=[w for w in d['blocks'] if w['s']==slope]
        chain([(w['l'],w['r']) for w in part],1<<base,(2<<base)-1)
        for w in part:
            l,r=w['l'],w['r'];m=(l+r)//2
            x=w['grid_23_or_coarser_miss'];assert l<=x<=r
            a,b=interval(x)
            assert ((a+(1<<32)-1)>>32)>(b>>32)
            assert [v['F'] for v in w['cases']]==list(range(24,31))
            for z in w['cases']:
                f=z['F']
                assert z['all_finer']==(f==30)
                left,center,right=[preimage(x,f,peak,f==30) for x in (l,m,r)]
                assert left[0]>center[1] and center[0]>right[1]
                upper=(left[1]-center[0])*(r-m)
                lower=(center[0]-right[1])*(m-l)
                assert upper>lower>0
                # (U-1)*D_l >= slope*(r-l). Prove the claimed lower bound
                # via an exact strict contradiction at D_l = bound - 1.
                minh=z['denominator_lower']
                if minh>1<<21:assert (upper-lower)*(minh-1)<slope*(r-l)*lower
                assert z['allowance_times_M']*minh>=peak*(1<<21)
                assert l<=z['x'][0] and z['x'][-1]<=r
                vals=[preimage(x,f,z['allowance_times_M'],f==30) for x in z['x']]
                gap=cross(z['x'],vals)
                assert gap==R(z['gap'])
                shortest=gap if shortest is None else min(shortest,gap)
        counts.append(len(part)+1)
    return dict(bound=sum(counts),octaves=counts,least_gap=str(shortest),peak=peak)
if __name__=='__main__':
    d=dict(grid=check_grid(),taper=check_taper())
    print(d)
    save('r2_validate',d,['common.py','r2_validate.py','r2_taper_proof.json','r2_pade.json'])
