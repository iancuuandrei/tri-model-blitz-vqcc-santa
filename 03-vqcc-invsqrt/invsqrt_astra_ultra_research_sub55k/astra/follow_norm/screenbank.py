from env_local import *
from filterrank import parse
from variant_sweep import checklane,unpack
from sparseproof import score,Search
from traces import model
from quadspan import combo
def rating(line,bank):
    v=line.split()
    ans=[]
    for p in (0,1):
        m=model(bank[int(v[p])])
        vals={int(t.split(',')[0]):combo(m,int(t.split(',')[p+1])) for t in v[3:]}
        ans.append(checklane(m,vals))
    return ans
def main():
    bank=list(map(parse,open('suitable.txt')))
    cases=[]
    from collections import Counter
    counts=Counter()
    for line in open('compressed_bank.txt'):
        m=rating(line,bank)
        counts[tuple(m)]+=1
        z=sum(i.bit_count()for i in m)
        if z>1:continue
        n,s=unpack(line,bank)
        forms=score(Search(dict(spec=s)))
        print(m,line.strip(),forms and {k:[v for v in x if v.startswith('3*')] for k,x in forms.items() if any(v.startswith('3*')for v in x)},flush=True)
        cases.append(dict(m=m,id=line.strip(),forms=forms))
    print(counts)
    save('screenbank.json',dict(matches=cases))
if __name__=='__main__':main()
