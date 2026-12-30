"""Search high-bin intercepts with a truncated signed product of XOR bits.
Use current, fixed phase angles. Count terms, NOT quantum gates.
"""
from atlas import *
data=np.load(HERE/'atlas.npz')
margin=np.where(data['invalid']>0,-(1<<57),data['margin'])
def approx(h,b,f,t=0,slope_change=0,all_intercepts=False):
    # Odd digits a,v. P+1/2 is approximated by a 2^(s-1)+v 2^(b-1).
    s=19-h
    a=2*(cen>>s)+1
    k=(cen>>b)&((1<<(s-b))-1)
    r=k&1
    slope=3*a
    if t:
        # closest odd grid, avoiding accidental bias
        slope=2*(slope>>(t+1))+1
    slope+=2*slope_change
    n=h+2-t
    assert (np.abs(slope)<(1<<n)).all()
    B=(slope+(1<<n)-1)//2
    acc=np.zeros_like(cen);terms=0
    for i in range(n):
        for j in range(s-b):
            pow2=i+j+t+s+b-27+f+1
            if pow2>=0:
                acc+= (1-2*(((B>>i)^(k>>j))&1))<<pow2
                terms+=1
    # scale 2^(f+1), variable cross part has constant parity.
    unit=2<<f
    base=(1<<24)+(3*a*a<<(2*s-4))+(5*a*a*a<<(3*s-31))
    base=(base+(1<<(22-f)))>>(23-f)
    # Explore biases per high cell, H = nearest integer of target parity.
    def calc(bias):return 2*((base+acc+unit*(1-r)+bias)//(2*unit))+r
    biases=2*np.arange(-4*(1<<f),4*(1<<f)+1)
    c=np.empty((len(biases),1<<h),np.int64)
    for it,offset in enumerate(biases):
        c[it]=score(calc(offset),margin).reshape(1<<h,-1).min(axis=1)
    m=c.max(axis=0)
    opt=np.argmax(c,axis=0)
    mm=m.min()
    # Alternative chosen by closeness to the exact polynomial, where possible.
    if all_intercepts:
        return m,((base[::1<<(13-h)])+biases[opt]),calc(np.repeat(biases[opt],1<<(13-h))),terms
    allowed=c>=max(1,mm)
    cost=np.where(allowed,abs(biases[:,None]),999)
    if mm>0:opt=np.argmin(cost,axis=0)
    bias=np.repeat(biases[opt],1<<(13-h))
    vals=calc(bias)
    I=(base+bias)[::1<<(13-h)]
    unsat=score(vals,margin)<=0
    um=2*cen+vals
    gaps=np.diff(um)
    ret=dict(h=h,b=b,frac=f,scale=t,terms=terms,intercepts=1<<h,slack=int(mm),bad_bins=int((m<=0).sum()),bad_cells=int(unsat.sum()),overlap=bool(np.any((gaps<128)&((gaps&1)==0))),bias_count=len(set(bias)),nominal_bad=int((score(calc(0),margin)<=0).sum()))
    return ret,I,vals
def run():
    out=[]
    for h in range(5,9):
        for b in (6,7,8):
            for f in (0,1,2,3,4):
                for t in (0,1,2,3):
                    a,I,v=approx(h,b,f,t)
                    out.append(a)
    out.sort(key=lambda t:(t['bad_bins'],t['terms'],t['bad_cells'],t['h'],-t['slack']))
    (HERE/'convolution.json').write_text(json.dumps(out,indent=1)+'\n')
    for h in range(5,9):
        for b in (6,7):
            sel=[a for a in out if a['h']==h and a['b']==b]
            print(sel[0],flush=True)
if __name__=='__main__':run()
