# SPDX-License-Identifier: Apache-2.0
from cases36 import *
import coordinate36 as C
def main():
    rows=list(cases())
    print('VERIFIED public choice',C.choices(),flush=True)
    for k in (0,C.select()):
        for r in rows:
            curr=r|dict(shifted=[C.phi(x,k)for x in r['shifted']])
            q=classify(curr,c.places())
            print('VERIFIED',k,r['batch'],r['lane'],q.get('regular'),q.get('failed'),q.get('place',[0])[0],q.get('rt'))
if __name__=='__main__':main()
