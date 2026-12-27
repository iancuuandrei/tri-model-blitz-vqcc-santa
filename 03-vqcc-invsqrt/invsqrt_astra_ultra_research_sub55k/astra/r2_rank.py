"""Reachable-wire rank. Columns are actual, simultaneously or temporally live
binary values on a deterministic subset of the legal input domain. The lower
bound credits all linear reuse across the entire forward pass."""
from r2_gain import *
class Rank:
    def __init__(self,n):
        self.piv={}
        self.n=n
        self.columns=0
        self.wit=hashlib.sha256()
    def push(self,bits):
        raw=np.packbits(np.asarray(bits,dtype=np.uint8)&1,bitorder='little').tobytes()
        v=int.from_bytes(raw,'little')
        self.columns+=1
        while v:
            k=v.bit_length()
            if k not in self.piv:
                self.piv[k]=v
                self.wit.update(self.columns.to_bytes(4,'little')+raw)
                return
            v^=self.piv[k]
    def word(self,v,n):
        for i in range(n):self.push(v>>i)
    def __len__(self):return len(self.piv)
def inject(R,v,slope,width,bits,bias=False):
    # l after reading the low l bits. Carry still holds the exact remainder
    # of the ordinary least-significant-first serial constant multiplication.
    c=(1<<(bits-2))*np.ones_like(v) if bias else 0
    for i in range(width):
        y=c+slope*((v>>i)&1)
        c=y>>1
        R.word(c,bits)
    return c
def calculate(xs,style='sign',repeat=1,force=False,outword=False,begin=3,stop=14,bias=False):
    R=Rank(len(xs));k,n=scale(xs)
    R.push(np.ones_like(xs))
    t=n*36
    js,cuts=schedule(26,27,(7,22))
    data=json.load(open('bkm_more.json'))['variants']['(26, 27, (7, 22), 1, 0)']
    logs=[];cost=base=0
    for i,(j,cut) in enumerate(zip(js,cuts)):
        j=int(j);b=(t<=cut).astype(I);s=2*b-1
        if j>stop:break
        if j>=begin:
            if j==begin:
                # Count required traces alone, credit all incoming wires separately.
                base=len(R)
            width=data['widths'][i-1] if i>0 else 28
            prev=len(R)
            if style=='raw':v=t;width=28
            if style=='offset':v=t-data['mins'][i-1]
            if style=='sign':v=(t-(1<<26))&((1<<width)-1)
            if style=='cut':v=(t-cut-1)&((1<<width)-1)
            if style=='absolute':v=np.abs(t-cut-1)
            if style=='ones':v=np.where(s>0,cut-t,t-cut-1)
            if style=='cutlo':v=(t-cut-1)&((1<<(width-1))-1);width-=1
            if style=='oneslo':v=np.where(s>0,cut-t,t-cut-1)&((1<<(width-1))-1);width-=1
            assert np.all(v>=0) and np.all(v<(1<<width))
            if force:R.word(v,width);R.push(b)
            if repeat==1:
                m=((1<<j)+s)**2
                inject(R,v,m,width,2*j+1,bias)
            elif repeat==2:
                m=(1<<j)+s
                inject(R,v,m,width,j+1)
                inject(R,v*m,m,width+j+1,j+1)
            elif repeat==3:
                # Splitting shift-add diagonals, not a serial multiplier.
                c=0
                for pos in range(width+2*j):
                    a=(v>>pos)&1
                    h=((v>>(pos-j-1))&1) if pos>=j+1 else 0
                    e=((v>>(pos-2*j))&1) if pos>=2*j else 0
                    c=(a+s*h+e+c+int(bias and pos==2*j-1))>>1
                    R.word(c,2)
            else:raise ValueError
        t+=(2*s*t+(t>>j)+(1<<(j-1)))>>j
        if j>=begin:
            if outword:R.word(t,28)
            logs.append(dict(index=i,j=j,m=width,added=len(R)-prev,cumulative=len(R)-base))
    return dict(style=style,mode=repeat,include_inputs=force,include_results=outword,begin=begin,stop=stop,
                constant_rank=base,rounding_bias=bias,charged=len(R)-base,rank=len(R),columns=R.columns,rank_witness_sha256=R.wit.hexdigest(),logs=logs)
def sample(count=8192):return np.sort(np.random.default_rng(202612271).choice(N,count,replace=False).astype(I)+1)
def main():
    xs=sample()
    print('sample',len(xs))
    records=[]
    for mode in (1,2,3):
        for style in ('offset','sign','cut','cutlo','oneslo'):
            r=calculate(xs,style,mode,True)
            print(style,mode,r['charged'],[q['cumulative'] for q in r['logs']],round(time.perf_counter()-start,2),flush=True)
            records.append(r)
    for style in ('offset','sign','cut','cutlo','oneslo'):
        r=calculate(xs,style,3,True,bias=True)
        print(style,'biased',r['rank'])
        records.append(r)
    for r in records:
        r['score_lower']={str(q):q*(r['rank']-q-1)*(2 if r['mode']==3 else 1) for q in (33,34,35)}
    save('r2_rank',dict(xs=len(xs),sample_sha256=hashlib.sha256(xs.astype('<i8').tobytes()).hexdigest(),records=records),['r2_rank.py','r2_gain.py','common.py','bkm_more.json','bkm.py'])
if __name__=='__main__':main()

