# SPDX-License-Identifier: Apache-2.0
"""Disjoint holdout, production examples and independent geometry diagnostics."""
from aggregate import *
def main():
    print('R37 proof archive',sealold())
    for key in ('38100','38601'):
        ps=read(key)
        bytype=collections.defaultdict(list)
        for t,a in ps:
            if t=='mul12'and len(a)==42:bytype['mul12'].append(a)
        R=rich(bytype['mul12'])
        print('observed geometry',key,R)
        for pref in ('oldB','oldA','sameB','pickB'):
            if not (res/(pref+'_'+key+'.wins')).exists():continue
            moves=[nex for t,i,j,idx,prev,out,nex in witnesses(pref+'_'+key,ps) if t=='mul12'and len(nex)==42]
            print(key,pref,rich(moves))
        del ps
    for mode in ('0','3'):
        a=[terms(line.split()[2:])for line in (res/'pilot'/('mul12_'+mode)/'accepted.dat').read_text().splitlines()if line.split()[1]=='42']
        print('admitted',mode,rich(a))
if __name__=='__main__':main()
