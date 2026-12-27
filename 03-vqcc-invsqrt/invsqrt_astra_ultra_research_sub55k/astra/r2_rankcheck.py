"""Independent GF(2) rank verification with direct prefix-of-product carry formulas.
The small deterministic legal set is a submatrix witness, never a statistical estimate.
"""
from common import *
from fractions import Fraction as R
class Matrix:
    def __init__(self):self.words=[]
    def add(self,v,width):
        for i in range(width):
            row=np.packbits(((v>>i)&1).astype(np.uint8),bitorder='big')
            self.words.append(int.from_bytes(row.tobytes(),'big'))
    def rank(self):
        # Eliminate at the other end, in a different column order, no stored pivots from the search.
        basis={}
        for value in self.words[::-1]:
            while value:
                key=value.bit_length()
                if key not in basis:basis[key]=value;break
                value^=basis[key]
        return len(basis)
def matrix(xs,r):
    ref=json.load(open('bkm_more.json'))['variants']['(26, 27, (7, 22), 1, 0)']
    a=Matrix();a.add(np.ones_like(xs),1)
    k,n=scale(xs)
    t=n*36
    for i,(j,cut) in enumerate(zip(ref['js'],ref['cuts'])):
        if j>14:break
        b=(t<=cut).astype(I);s=2*b-1
        if j>=3:
            m=ref['widths'][i-1]
            if r['style']=='sign':v=(t-(1<<26))%(1<<m)
            elif r['style']=='oneslo':
                m-=1
                v=np.where(t<=cut,cut-t,t-cut-1)%(1<<m)
            else:raise ValueError(r)
            a.add(b,1);a.add(v,m)
            mode=r['mode']
            if mode<=2:
                p=(1<<j)+s
                h=2*j+1 if mode==1 else j+1
                w=p**2 if mode==1 else p
                for passno in range(mode):
                    for z in range(1,m+1):
                        carry=(w*(v%(1<<z)))>>z
                        a.add(carry,h)
                    v=v*w;m+=j+1
            else:
                for z in range(1,m+2*j+1):
                    prefix=v%(1<<z)
                    prefix+=((v%(1<<max(0,z-j-1)))<<(j+1))*s
                    prefix+=(v%(1<<max(0,z-2*j)))<<(2*j)
                    if r['rounding_bias'] and z>=2*j:prefix+=1<<(2*j-1)
                    carry=prefix//(1<<z)
                    assert -1<=carry.min()<=carry.max()<=2
                    a.add(carry,2)
        t=(t*((1<<j)+s)**2+(1<<(2*j-1)))>>(2*j)
    rank=a.rank()
    assert rank==r['rank'] and len(a.words)==r['columns']
    return rank
def rotation_bound():
    # N>2^21 disjoint phase targets, even reducing modulo 1/8.
    prevlow=1<<65
    gap=1<<65
    lo=1<<20
    # start earlier than 2^20 to retain >2^21 inputs in one tiny interval
    lo=1<<18
    high=None;last=None
    for x in range(lo,N+1):
        r=math.isqrt((1<<130)//x)
        y=(r+1)//2;t=r>>25
        if high is None:high=y+t
        gap=min(gap,prevlow-(y+t));prevlow=y-t
    assert gap>0 and high-prevlow<1<<61
    rotations=(N-lo).bit_length()
    assert rotations==22
    # Rigorous coarse lower bound using pi<4. With 22 rotations or more,
    # eps <= 4*tol(N)/2^64/22 < 2^-37, so price > 22*(.56*37+5.3)/4.
    power=0
    while (4*t<<(power+1))<22*(1<<64):power+=1
    cheap=R(22,4)*(R(56,100)*power+R(53,10))
    return dict(first=lo,last=N,count=N-lo+1,min_gap=gap,span=high-prevlow,rotations=rotations,
        tol_last=t,eps_lt_power=power,min_rotation_charge=str(cheap),float_charge=float(cheap))
def main():
    data=json.load(open('r2_rank.json'))
    xs=np.sort(np.random.default_rng(202612271).choice(N,8192,replace=False).astype(I)+1)
    assert hashlib.sha256(xs.astype('<i8').tobytes()).hexdigest()==data['sample_sha256']
    rb=rotation_bound()
    profiles=[]
    for mode in (1,2,3):
        for biased in ([False,True] if mode==3 else [False]):
            record=min((v for v in data['records'] if v['mode']==mode and v['rounding_bias']==biased),key=lambda r:r['rank'])
            rank=matrix(xs,record)
            prices={}
            for q in (33,34,35):
                count=(rank-q-1)*(2 if mode==3 else 1)
                prices[str(q)]=dict(products=count,alone=q*count,with_rotations_lower=float(q*(count+R(rb['min_rotation_charge']))))
            profiles.append(dict(mode=mode,bias=biased,rank=rank,style=record['style'],prices=prices))
            print(profiles[-1],flush=True)
    save('r2_rankcheck',dict(rotation=rb,profiles=profiles,witness_x=xs.tolist()),['common.py','r2_rankcheck.py','r2_rank.json','bkm_more.json'])
if __name__=='__main__':main()
