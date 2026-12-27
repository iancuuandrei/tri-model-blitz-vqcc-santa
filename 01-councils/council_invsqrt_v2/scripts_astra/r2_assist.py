"""Check what 'd-assisted' means on physical codes. Detect collisions
when the low bit is dropped and test Clifford phase decoding on witnesses."""
from r2_env import *
sys.path.insert(0,str(LS))
import core,folded
from exception import adjust_pre_div2
def quad(code,target):
    A=words(code,27);B={}
    rankput(B,(1<<len(code))-1)
    for i,t in enumerate(A):
        rankput(B,t)
        for u in A[:i]:rankput(B,u&t)
    sz=len(B);rankput(B,words(target,1)[0])
    return dict(columns_rank=sz,augmented=len(B),rows=len(code))
def main():
    x=np.arange((1<<20)+1,(1<<20)+65537,dtype=I)
    k,q,p,dummy,_=adjust_pre_div2(x);d=q*2+1
    u=2*p+folded.correction()[(p>>7)+2048]
    out={}
    for t,name in [(u>>1,'half'),(9*u>>4,'nine'),(27*u>>5,'twenty_seven')]:
        code=((q&127)<<20)|(t&1048575)
        out[name]=dict(U0=quad(code,u),P0=quad(code,p))
    m5=PEER/'scripts_fable/m5b_results.json'
    costs=load(m5)
    groups=defaultdict(list)
    for z in costs['rows']:
        groups[z['c1_supply']+'_'+z['model']].append(z['score'])
    m5_bill={k:dict(n=len(v),minimum=min(v),maximum=max(v)) for k,v in groups.items()}
    f=min(costs['idealised_floor'],key=lambda t:t['score_floor'])
    print(out,m5_bill,f)
    report('assist',dict(physical=out,m5=m5_bill,m5_floor=f),[LS/'exception.py',LS/'folded.py',LS/'vendor/imodel.py',m5])
if __name__=='__main__':main()
