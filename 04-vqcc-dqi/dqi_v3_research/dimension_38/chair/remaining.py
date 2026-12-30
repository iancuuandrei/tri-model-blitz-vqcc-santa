# SPDX-License-Identifier: Apache-2.0
from project import *
def remaining():
    for name in ('pickB_38100','pickB_38601'):
        ids={int(x['i'])for x in csv.DictReader((res/('final_'+name+'.tsv')).open(),delimiter=' ') if int(x['result'])==-1}
        for typ,x,t in windows(name):
            if int(x['i'])not in ids:continue
            yield name,typ,x,t
def main():
    cc=collections.Counter()
    for name,typ,x,t in remaining():
        p=peel(t);dims=tuple(sorted(el(q)[0]for q in zip(*p)))
        cc[typ,len(p),dims,int(x['before'])=={'lift':166,'mul12':42,'mul24':99,'wr12':62}[typ]]+=1
    print(cc)
if __name__=='__main__':main()
