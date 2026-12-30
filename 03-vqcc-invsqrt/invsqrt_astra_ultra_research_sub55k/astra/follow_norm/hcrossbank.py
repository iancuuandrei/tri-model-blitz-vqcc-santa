from hcross import *
from filterrank import parse
from make_pairs import unpack
import collections
def run():
    bank=list(map(parse,open('suitable.txt')))
    good={}
    count=0
    for line in open('compressed_bank.txt'):
        n,s=unpack(line,bank)
        d=dict(nets=n,spec=s)
        count+=1
        for i in [6,4]:
            z,h=expanded(d,i)
            result=z.check(fl(i),z.aid,bitflag(i))
            if result:good[str((count,i))]=dict(h=h,id=line.strip(),solution=result)
    print(len(good),count)
    save('hcrossbank.json',dict(matches=good,net_pairs=count))
if __name__=='__main__':run()
