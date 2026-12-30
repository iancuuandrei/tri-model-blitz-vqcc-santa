# SPDX-License-Identifier: Apache-2.0
from unknowns import *
if psutil.cpu_count()>6:psutil.Process().cpu_affinity([6])
from parities import profile,parity
def detail(p):
    p=peel(p)
    D=[el(q)[0]for q in zip(*p)]
    F=[profile(p,i)for i in range(3)]
    H=[min(f[1:]) for f in F]
    if 6 in D and any(d==6 and h>=5 and len(p)<=14 for d,h in zip(D,H)):reason='Hamming'
    elif any(not parity(f,len(p))for f in F):reason='Walsh'
    else:reason='open'
    return dict(shape=D,floors=H,k=len(p),reason=reason)
def main():
    report={}
    for name in ('pickB_38100','pickB_38601'):
        unresolved={int(r['i'])for r in csv.DictReader((res/('cert_'+name+'.tsv')).open(),delimiter=' ') if r['result']=='-1'}
        for typ,x,t in windows(name):
            if int(x['i'])in unresolved and int(x['before'])=={'wr12':62,'mul12':42,'mul24':99,'lift':166}[typ]:
                report[name+'_'+x['i']]=dict(t=typ,**detail(t))
    parent=[terms(x.split()[4:])for x in (com/'admitted.txt').read_text().splitlines()]
    for name,i,t,j,idx in json.loads((res/'feedback.json').read_bytes())['VERIFIED']['unknowns']:
        report[name+'_'+str(i)]=dict(t=t,**detail([parent[j][u]for u in idx]))
    print(report)
    save(res/'basecheck.json',report)
if __name__=='__main__':main()
