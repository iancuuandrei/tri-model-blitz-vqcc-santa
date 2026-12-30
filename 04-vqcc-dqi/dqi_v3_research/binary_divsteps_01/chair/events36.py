# SPDX-License-Identifier: Apache-2.0
from archive36 import *
def events():
    with zipfile.ZipFile(OLD/'evidence.zip') as h:
        def pull(k):return json.loads(h.read('isolated/stack/'+k+'.json'))
        paths,order=pull('calls'),pull('path_order')
    print('VERIFIED',len(paths),len(order),type(order[0]),str(order[:10]),str(paths[0])[:255])
    import itertools
    def where(j):
        a=paths[j];p=a['path'].split(' > ')
        for i,k in enumerate(p):
            if k.split('/')[-1]=='narrow19':
                return a['stage']+' '+' '.join(t.split('/')[-1] for t in p[i-5:i])
    return [(v,len(list(g))) for v,g in itertools.groupby(where(j) for j in order) if v is not None]
if __name__=='__main__':
    es=events()
    print('VERIFIED',len(es),Counter(n for v,n in es))
    for j,(v,n) in enumerate(es):
        if j==0 or v!=es[j-1][0]:print(j,n,v)
