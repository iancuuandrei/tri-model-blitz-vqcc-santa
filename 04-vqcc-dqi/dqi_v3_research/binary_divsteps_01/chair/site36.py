# SPDX-License-Identifier: Apache-2.0
from archive36 import *
def split():
    record=defaultdict(Counter)
    for stage,t,path,attr in ledger():
        for i,k in enumerate(path):
            label=k.split('/')[-1]
            if label in ('fresh17','reduced17','narrow19'):
                chain=path[max(0,i-2):i]
                key=stage+' | '+' > '.join(chain)
                record[label][key]+=t
                break
    return record
if __name__=='__main__':
    data=split()
    for k,j in data.items():
        print('VERIFIED',k,sum(j.values()),sum(j.values())//int(k[-2:]))
        for z,v in j.items():print(v,z)

    def num(needle,size=19,which='narrow19'):
        return sum(t for k,t in data[which].items() if needle in k)//size
    use={name:num(name) for name in ['npclose.py','return_pass.py','lift64.py','last_return_retained_norm.py','phase6.py','nested_norm_inverse.py']}
    assert sum(use.values())==195
    counts={z:sum(c.values())//int(z[-2:]) for z,c in data.items()}
    assert counts=={'narrow19':195,'fresh17':10,'reduced17':4}
    p=Counter()
    for stage,t,path,attr in ledger():
        for i,k in enumerate(path):
            if k.split('/')[-1] in ('phase_trace_quotient_six','emit17','phase_inverse_six','inverse_three'):
                p[stage+' | '+' > '.join(path[max(0,i-2):i+1])]+=t
                break
    print('VERIFIED',dict(p))
    print('VERIFIED',use,counts)
    save('sites',dict(labels=data,counts=counts,narrow=use,billing=p),
       scope='Only call contexts, with no inferred availability of a second norm. The hook into inv3 and matching return masks must be checked before combining.')
