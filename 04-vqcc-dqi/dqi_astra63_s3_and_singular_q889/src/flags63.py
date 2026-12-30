from diagnose63 import *
import random
rng=random.Random(631)
for t in range(16,36):
    err,lam,om=v.make(rng,t)
    g,y,a,bb=v.data8(M.syndromes(err))
    try:p,f,c=v.extractor_old(y)
    except M.DomainFailure as e: print(t,e); continue
    print(t,[i for i in f if f[i]],[i for i,x in enumerate(p) if x==Z])
